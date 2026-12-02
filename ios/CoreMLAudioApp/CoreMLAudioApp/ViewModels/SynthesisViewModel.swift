import AVFoundation
import SwiftUI

/// 合成・再生・録音のオーケストレーションを担う ViewModel
@MainActor
@Observable
final class SynthesisViewModel {

    // MARK: - UI State

    var status: String = "待機中"
    var isProcessing: Bool = false
    var progress: Double = 0
    var errorMessage: String?
    /// 合成の構成。A / B / C は正式評価と同じ設定で、`.custom` のときだけ下の 3 つの選択を使う
    var selectedPreset: SynthesisPreset = .b
    /// カスタム構成の精度
    var selectedPrecision: ModelPrecision = .float16
    /// 計算デバイスの設定。3 モデル同じ指定の 4 種類と、HiFi-GAN だけ CPU にする設定（条件 C）から選ぶ
    var selectedComputeUnit: AppComputeSetting = .cpuAndGPU
    /// HiFi-GAN 入力 shape バリアント。本番デフォルトは `.fixed262` (実機テストで全 computeUnits 安定)。
    /// 他の RangeDim 系は研究用に残してあり、UI から切り替えられる。
    var selectedShapeMode: ShapeModeOption = .fixed262

    /// 今の選択で合成に使う設定
    var currentSetting: PipelineSetting {
        if let setting = selectedPreset.setting { return setting }
        return PipelineSetting(
            precision: selectedPrecision,
            encoderUnit: selectedComputeUnit.encoderDecoderUnit,
            decoderUnit: selectedComputeUnit.encoderDecoderUnit,
            hifiganUnit: selectedComputeUnit.hifiganUnit,
            shapeMode: selectedShapeMode,
            padDecoderInput: false,
            waveformPreprocess: .trimAndFade
        )
    }

    /// 直近の合成に使った構成（結果の表示に使う）
    private(set) var resultPreset: SynthesisPreset?

    var canPlay: Bool { synthesisResult != nil && !isProcessing }
    private(set) var isPlaying: Bool = false
    var hasResult: Bool { synthesisResult != nil }

    // MARK: - Audio Source

    var audioSource: AudioSource = .bundledSample
    var recordings: [URL] = []

    // MARK: - Recording State

    private(set) var isRecording: Bool = false
    private(set) var recordingTime: TimeInterval = 0
    var maxRecordingDuration: TimeInterval { AudioRecorder.maxDuration }

    // MARK: - Private

    private let synthesizer = AudioSynthesizer()
    private let audioPlayer = AudioPlayer()
    private let audioRecorder = AudioRecorder()
    private let stabilityTester = VocoderStabilityTester()
    private let loadTimingTester = ModelLoadTimingTester()
    private(set) var synthesisResult: SynthesisResult?
    private var playbackContinuation: CheckedContinuation<Void, Never>?

    /// 合成処理の高速化の指定（応答時間の計測モードで変更前と比べるときだけ変える）
    var synthesisOptimizations: SynthesisOptimizations = .adopted

    /// 通常操作の応答時間の計測点（応答時間の計測モードのときだけ設定する。nil なら何もしない）
    var responseProbe: ResponseTimeProbe? {
        didSet { audioPlayer.responseProbe = responseProbe }
    }

    // 安定性テストのサマリ（テスト直後に表示する）
    private(set) var stabilityCsvURL: URL?
    private(set) var stabilitySummary: String?

    // 差分テストのサマリ
    private(set) var diffCsvURL: URL?
    private(set) var diffSummary: String?

    // ロード時間計測のサマリ
    private(set) var loadTimingCsvURL: URL?
    private(set) var loadTimingSummary: String?

    // MARK: - Init

    init() {
        audioPlayer.onPlaybackFinished = { [weak self] in
            Task { @MainActor in
                guard let self = self else { return }
                self.isPlaying = false
                self.responseProbe?.mark(.end)
                if let cont = self.playbackContinuation {
                    self.playbackContinuation = nil
                    cont.resume()
                }
            }
        }
        audioRecorder.onRecordingFinished = { [weak self] url in
            Task { @MainActor in
                self?.isRecording = false
                self?.recordingTime = 0
                if let url {
                    self?.loadRecordings()
                    self?.audioSource = .recording(url)
                } else {
                    self?.errorMessage = "録音に失敗しました"
                }
            }
        }
        audioRecorder.onTimeUpdate = { [weak self] time in
            Task { @MainActor in self?.recordingTime = time }
        }
        loadRecordings()
    }

    // MARK: - Recording Actions

    func startRecording() {
        errorMessage = nil
        AVAudioApplication.requestRecordPermission { [weak self] granted in
            Task { @MainActor in
                guard let self else { return }
                guard granted else {
                    self.errorMessage = "マイクの使用が許可されていません。設定アプリから許可してください。"
                    return
                }
                do {
                    try self.audioRecorder.startRecording()
                    self.isRecording = true
                    self.recordingTime = 0
                } catch {
                    self.errorMessage = "録音開始エラー: \(error.localizedDescription)"
                }
            }
        }
    }

    func stopRecording() {
        audioRecorder.stopRecording()
    }

    func loadRecordings() {
        recordings = AudioRecorder.recordings()
    }

    func deleteRecording(at url: URL) {
        try? AudioRecorder.deleteRecording(at: url)
        if case .recording(let selected) = audioSource, selected == url {
            audioSource = .bundledSample
        }
        loadRecordings()
    }

    // MARK: - Synthesis Actions

    /// 現在の選択（構成）でモデルを読み込む。
    /// `runSynthesis()` の先頭と同じ `loadModels` を呼ぶので、読み込み済みなら何もしない
    func loadModelsForCurrentSelection() throws {
        try loadModels(for: currentSetting)
    }

    private func loadModels(for setting: PipelineSetting) throws {
        try synthesizer.loadModels(
            precision: setting.precision,
            computeUnits: setting.encoderUnit.mlComputeUnits,
            decoderComputeUnits: setting.decoderUnit.mlComputeUnits,
            hifiganComputeUnits: setting.hifiganUnit.mlComputeUnits,
            shapeMode: setting.shapeMode
        )
    }

    func runSynthesis() async {
        responseProbe?.reset()
        responseProbe?.mark(.entry)
        errorMessage = nil
        synthesisResult = nil
        resultPreset = nil
        isProcessing = true
        progress = 0
        defer { isProcessing = false }

        let preset = selectedPreset
        let setting = currentSetting

        // 未生成バリアントはここで弾く (ロード失敗より早く UI に伝える)
        if !setting.shapeMode.isAvailable(for: setting.precision) {
            errorMessage = "\(setting.precision.rawValue) + \(setting.shapeMode.displayName) のモデルは生成されていません"
            status = "エラー"
            return
        }

        do {
            status = "モデル読み込み中..."
            try loadModels(for: setting)
            responseProbe?.mark(.a)
            status = "モデルロード完了 (構成 \(preset.shortName))"

            let inputURL: URL
            switch audioSource {
            case .bundledSample:
                guard let url = Bundle.main.url(forResource: "input_sample", withExtension: "wav") else {
                    errorMessage = "input_sample.wav がバンドルに見つかりません"
                    return
                }
                inputURL = url
            case .recording(let url):
                guard FileManager.default.fileExists(atPath: url.path) else {
                    errorMessage = "録音ファイルが見つかりません: \(url.lastPathComponent)"
                    return
                }
                inputURL = url
            }

            let result = try await synthesizer.synthesize(
                inputURL: inputURL,
                precision: setting.precision,
                computeUnit: setting.encoderUnit,
                decoderComputeUnit: setting.decoderUnit,
                hifiganComputeUnit: setting.hifiganUnit,
                padDecoderInput: setting.padDecoderInput,
                waveformPreprocess: setting.waveformPreprocess,
                optimizations: synthesisOptimizations,
                onProgress: { [weak self] (statusText: String, progressValue: Double) in
                    self?.status = statusText
                    self?.progress = progressValue
                    self?.responseProbe?.recordProgress(progressValue)
                }
            )

            responseProbe?.mark(.b)
            synthesisResult = result
            resultPreset = preset
            saveMelArtifacts(result: result)
            saveTimingArtifact(result: result)
            responseProbe?.mark(.c)
            status = "合成完了"
            progress = 1.0
            await playOutputAndAwaitCompletion()
        } catch {
            errorMessage = error.localizedDescription
            status = "エラー"
        }
    }

    private func saveMelArtifacts(result: SynthesisResult) {
        // 入力メル: 全組み合わせで同じなので固定名で上書き
        do {
            try MelArtifactWriter.write(
                melData: result.inputMelSpectrogram,
                frameCount: result.inputFrameCount,
                nMels: result.nMels,
                baseName: "input_mel"
            )
        } catch {
            print("[MelArtifactWriter] 入力メル保存失敗: \(error.localizedDescription)")
        }

        // 出力メル: 精度・デバイスでファイル名を分ける
        let baseName = "output_mel_\(result.precision.rawValue)_\(result.computeLabel)"
        do {
            try MelArtifactWriter.write(
                melData: result.outputMelSpectrogram,
                frameCount: result.outputFrameCount,
                nMels: result.nMels,
                baseName: baseName
            )
        } catch {
            print("[MelArtifactWriter] 出力メル保存失敗 (\(baseName)): \(error.localizedDescription)")
        }
    }

    private func saveTimingArtifact(result: SynthesisResult) {
        do {
            try TimingJsonWriter.write(
                timing: result.timing,
                precision: result.precision,
                computeUnitLabel: result.computeLabel
            )
        } catch {
            print("[TimingJsonWriter] 保存失敗: \(error.localizedDescription)")
        }
    }

    /// Float16 fixed262 を `.cpuAndGPU` と `.all` で実行して出力波形の差分を比較する。
    /// 結果は `Documents/Result/stability/vocoder_diff_f16_fixed262_<timestamp>.csv` と
    /// 同名 prefix の `.npy` 3 本 (cpuAndGPU / all / diff) に保存される。
    func runVocoderDiffTest() async {
        errorMessage = nil
        diffCsvURL = nil
        diffSummary = nil
        isProcessing = true
        progress = 0
        status = "差分テスト開始..."
        defer { isProcessing = false }

        let csvURL = await stabilityTester.runFloat16Fixed262DiffTest(onProgress: { [weak self] message in
            self?.status = message
        })
        diffCsvURL = csvURL
        diffSummary = status   // status の最終メッセージ ("差分テスト完了 — diff: ...") を表示用に保持
        progress = 1.0
    }

    /// HiFi-GAN の shape バリアント × 3 computeUnits を網羅的に試して結果を CSV に書き出す。
    /// 結果は `Documents/Result/stability/vocoder_stability_<timestamp>.csv` に保存される。
    func runStabilityTest() async {
        errorMessage = nil
        stabilityCsvURL = nil
        stabilitySummary = nil
        isProcessing = true
        progress = 0
        status = "安定性テスト開始..."
        defer { isProcessing = false }

        let (results, csvURL) = await stabilityTester.runAll(onProgress: { [weak self] message in
            self?.status = message
        })

        stabilityCsvURL = csvURL

        // サマリ: status 別件数 + 飽和(>=0.99)した組み合わせ数
        let total = results.count
        let success = results.filter { $0.status == "success" }.count
        let saturated = results.filter { ($0.stats?.ratioOver099 ?? 0) > 0.5 || ($0.stats?.ratioUnderMinus099 ?? 0) > 0.5 }.count
        let nans = results.filter { ($0.stats?.nanCount ?? 0) > 0 }.count
        let failed = total - success
        stabilitySummary = "実行: \(total) / 成功: \(success) / 失敗: \(failed) / 飽和: \(saturated) / NaN: \(nans)"
        status = "安定性テスト完了"
        progress = 1.0
    }

    /// 本番 12 セル（精度3 × デバイス4, shape=fixed262）の 3 モデルロード時間を
    /// 「初回 / キャッシュ後」で計測して CSV に書き出す。
    ///
    /// 真の初回（コンパイル/特殊化込み）を採るには、アプリ起動直後・合成を一度も
    /// 実行する前にこのテストを走らせること（OS のコンパイルキャッシュはプロセスを
    /// またいで残るため）。
    func runLoadTimingTest() async {
        errorMessage = nil
        loadTimingCsvURL = nil
        loadTimingSummary = nil
        isProcessing = true
        progress = 0
        status = "ロード時間計測開始..."
        defer { isProcessing = false }

        let (results, csvURL) = await loadTimingTester.runAll(onProgress: { [weak self] message in
            self?.status = message
        })

        loadTimingCsvURL = csvURL
        let total = results.count
        let success = results.filter { $0.status == "success" }.count
        let missing = results.filter { $0.status == "model_missing" }.count
        let failed = total - success - missing
        loadTimingSummary = "計測: \(total) / 成功: \(success) / 未生成: \(missing) / 失敗: \(failed)"
        status = "ロード時間計測完了"
        progress = 1.0
    }

    func playOutput() {
        guard let result = synthesisResult else { return }
        let baseName = "\(result.precision.rawValue)_\(result.computeLabel)"
        do {
            try audioPlayer.play(
                waveform: result.outputWaveform,
                sampleRate: AudioFeatureExtractor.sampleRate,
                baseName: baseName
            )
            isPlaying = true
        } catch {
            errorMessage = "再生エラー: \(error.localizedDescription)"
        }
    }

    private func playOutputAndAwaitCompletion() async {
        guard let result = synthesisResult else { return }
        let baseName = "\(result.precision.rawValue)_\(result.computeLabel)"
        do {
            responseProbe?.mark(.d)
            try audioPlayer.play(
                waveform: result.outputWaveform,
                sampleRate: AudioFeatureExtractor.sampleRate,
                baseName: baseName
            )
            isPlaying = true
        } catch {
            errorMessage = "再生エラー: \(error.localizedDescription)"
            return
        }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            playbackContinuation = cont
        }
    }

}
