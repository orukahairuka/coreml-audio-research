import CoreML
import Foundation

/// 正式 RTF 測定モード（起動時の環境変数 `CMLA_RTF_BENCH=1`）
///
/// 合成の経路は正式評価の一括合成（`FormalEvalRunner.synthesize`）と同じ:
/// range1・fullInput・Encoder → Decoder（T 回）→ HiFi-GAN → デエンファシス。違いは次の 3 点だけ。
///   - 同じ入力を、ウォームアップ `W` 回のあと `R` 回続けて合成し、1 回ごとに時間を記録する
///   - 出力の wav・npy は保存しない（ファイル I/O を測定に入れない。既存の正式合成結果にも触れない）
///   - 1 回ごとにメモリ（phys_footprint とその最大値）・端末の熱状態（`ProcessInfo.thermalState`）・電池を記録する
///
/// 計測範囲（開発者の `synthesis.py` の `with t.no_grad():` 以降、`sf.write` の前までに対応）:
///   `rtf_wall_ms` = Encoder の入力配列の作成から、デエンファシスの終わりまで
///   （Encoder・Decoder・HiFi-GAN の predict、その間の配列の処理、HiFi-GAN 出力の [Float] への読み出し、デエンファシス）
///   入力 wav の読み込みとメルの計算は含めない（入力ごとに 1 回だけ行い、反復では使い回す）。モデルの読み込みも含めない。
///
/// 入力の順番・ブロック・構成の順番はホスト（`metrics/rtf_official/run_rtf_official.py`）が決めて渡す。
/// アプリは状態を持たず、起動ごとに `Documents/Result/rtf_official/<study>/` に 1 起動 1 ファイルで書く
/// （再開はホストが、取り出した CSV を見て、終わっていない入力だけを渡して起動し直す）。
///
/// | 変数 | 内容 |
/// |---|---|
/// | `CMLA_RTF_STUDY` | 出力先のフォルダ名 |
/// | `CMLA_RTF_LAUNCH` | 起動の ID（ホストが付ける。ファイル名になる） |
/// | `CMLA_RTF_LABEL` | 構成のラベル（A / B / C） |
/// | `CMLA_RTF_PRECISION` | `Float32` / `Float16` / `Int8` |
/// | `CMLA_RTF_CU_ENC` / `_DEC` / `_HIFI` | モデルごとの Compute Units |
/// | `CMLA_RTF_DEC_INPUT` | `grow` / `padT` |
/// | `CMLA_RTF_SPEAKER` | 入力の話者フォルダ（`Documents/RTFInputs/<話者>/`） |
/// | `CMLA_RTF_NAMES` | 入力の名前（`<参照>_<話者>`）をカンマ区切りで。この順に測る |
/// | `CMLA_RTF_WARMUPS` | 入力ごとのウォームアップ回数 |
/// | `CMLA_RTF_REPEATS` | 入力ごとの本測定の回数 |
/// | `CMLA_RTF_THERMAL_WAIT_S` | 起動直後に熱状態が nominal になるまで待つ上限（秒）。0 なら待たない |
enum RTFBenchRunner {

    struct Config {
        let study: String
        let launch: String
        let label: String
        let precision: ModelPrecision
        let units: [String: ComputeUnitOption]
        let padDecoderInput: Bool
        let speaker: String
        let names: [String]
        let warmups: Int
        let repeats: Int
        let thermalWaitSeconds: Double
        /// Decoder の 1 ステップを区間ごとに測る（`CMLA_RTF_PROFILE=1`、省略時は測らない）。
        /// 測るときは `iter_*.csv` の `dec_prof_*` 列と、ステップごとの `steps_<launch>.csv` を書く
        var profileDecoder = false
        /// Decoder の入力長を固定して predict だけを測る調査（`CMLA_RTF_SHAPE_SWEEP`、省略時は通常の測定）
        var shapeSweep: ShapeSweep?

        /// 長さ 1〜`maxLength` を `order` の順に、各長さで初回 1 回 → ウォームアップ `warmups` 回 → 本測定 `repeats` 回。
        /// そのあと、長さを毎回変える周回（grow と同じく呼ぶたびに形が変わる）を `cycles` 周
        struct ShapeSweep {
            /// `asc` / `desc` / `shuffle`
            let order: String
            let maxLength: Int
            let cycles: Int
            let seed: UInt64

            func lengths() -> [Int] {
                let ascending = Array(1...maxLength)
                switch order {
                case "desc": return ascending.reversed()
                case "shuffle":
                    // 再現できるように、種から決まる乱数で並べ替える
                    var state = seed
                    var result = ascending
                    for i in stride(from: result.count - 1, to: 0, by: -1) {
                        state = state &* 6364136223846793005 &+ 1442695040888963407
                        result.swapAt(i, Int((state >> 33) % UInt64(i + 1)))
                    }
                    return result
                default: return ascending
                }
            }
        }

        static var isRequested: Bool { ProcessInfo.processInfo.environment["CMLA_RTF_BENCH"] == "1" }

        static func fromEnvironment(_ env: [String: String] = ProcessInfo.processInfo.environment) throws -> Config {
            func value(_ key: String) throws -> String {
                guard let v = env[key], !v.isEmpty else { throw FormalEvalConfig.ConfigError.missing(key) }
                return v
            }
            func safe(_ key: String) throws -> String {
                let v = try value(key)
                let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_."))
                guard v.unicodeScalars.allSatisfy({ allowed.contains($0) }), !v.hasPrefix(".") else {
                    throw FormalEvalConfig.ConfigError.invalid(key, v)
                }
                return v
            }
            func int(_ key: String) throws -> Int {
                let v = try value(key)
                guard let n = Int(v), n >= 0 else { throw FormalEvalConfig.ConfigError.invalid(key, v) }
                return n
            }
            let p = try value("CMLA_RTF_PRECISION")
            guard let precision = ModelPrecision(rawValue: p) else { throw FormalEvalConfig.ConfigError.invalid("CMLA_RTF_PRECISION", p) }
            var units: [String: ComputeUnitOption] = [:]
            for (role, key) in [("encoder", "CMLA_RTF_CU_ENC"), ("decoder", "CMLA_RTF_CU_DEC"), ("hifigan", "CMLA_RTF_CU_HIFI")] {
                let v = try value(key)
                guard let unit = ComputeUnitOption(rawValue: v) else { throw FormalEvalConfig.ConfigError.invalid(key, v) }
                units[role] = unit
            }
            let decInput = try value("CMLA_RTF_DEC_INPUT")
            guard decInput == "grow" || decInput == "padT" else {
                throw FormalEvalConfig.ConfigError.invalid("CMLA_RTF_DEC_INPUT", decInput)
            }
            let names = try value("CMLA_RTF_NAMES").split(separator: ",").map({ $0.trimmingCharacters(in: .whitespaces) })
            let repeats = try int("CMLA_RTF_REPEATS")
            guard repeats > 0 else { throw FormalEvalConfig.ConfigError.invalid("CMLA_RTF_REPEATS", "0") }
            var config = Config(
                study: try safe("CMLA_RTF_STUDY"), launch: try safe("CMLA_RTF_LAUNCH"), label: try safe("CMLA_RTF_LABEL"),
                precision: precision, units: units, padDecoderInput: decInput == "padT", speaker: try safe("CMLA_RTF_SPEAKER"),
                names: names, warmups: try int("CMLA_RTF_WARMUPS"), repeats: repeats,
                thermalWaitSeconds: Double(try int("CMLA_RTF_THERMAL_WAIT_S"))
            )
            config.profileDecoder = env["CMLA_RTF_PROFILE"] == "1"
            if let order = env["CMLA_RTF_SHAPE_SWEEP"], !order.isEmpty {
                guard ["asc", "desc", "shuffle"].contains(order) else {
                    throw FormalEvalConfig.ConfigError.invalid("CMLA_RTF_SHAPE_SWEEP", order)
                }
                let maxLength = env["CMLA_RTF_SHAPE_MAX"].flatMap({ Int($0) }) ?? 40
                guard maxLength > 0 else { throw FormalEvalConfig.ConfigError.invalid("CMLA_RTF_SHAPE_MAX", "\(maxLength)") }
                config.shapeSweep = ShapeSweep(
                    order: order, maxLength: maxLength,
                    cycles: env["CMLA_RTF_SHAPE_CYCLES"].flatMap({ Int($0) }) ?? repeats,
                    seed: env["CMLA_RTF_SHAPE_SEED"].flatMap({ UInt64($0) }) ?? 1
                )
            }
            return config
        }

        var directory: URL {
            FormalEvalConfig.documents.appendingPathComponent("Result/rtf_official/\(study)", isDirectory: true)
        }
        var inputDirectory: URL {
            FormalEvalConfig.documents.appendingPathComponent("RTFInputs/\(speaker)", isDirectory: true)
        }
    }

    static let iterHeader = [
        "launch", "label", "precision", "input", "T", "input_samples", "position_in_launch", "phase", "rep",
        "global_iter", "started_at", "rtf_wall_ms", "encoder_wall_ms", "decoder_wall_ms", "hifigan_wall_ms", "deemph_ms",
        "encoder_predict_ms", "decoder_predict_ms", "hifigan_predict_ms", "output_samples", "audio_sec", "rtf",
        "wave_nonfinite", "wave_rms", "wave_peak", "footprint_mb", "footprint_peak_mb", "thermal_state",
        "battery_level", "battery_state", "low_power_mode", "status", "error",
        // CMLA_RTF_PROFILE=1 のときだけ埋まる。Decoder の全ステップの合計 (ms) を 3 区間にまとめたもの
        "dec_prof_prepare_ms", "dec_prof_predict_ms", "dec_prof_after_ms", "dec_prof_span_ms",
    ]

    /// Decoder の区間（`ProfileStage`）を 3 つにまとめる
    /// - prepare: 入力テンソルの準備（配列の確保・0 埋め・書き込み・検査、pos、FeatureProvider）
    /// - predict: Core ML の prediction 呼び出し
    /// - after: 出力の取得と次の入力への反映（出力の取り出し、次フレームの読み出し、進捗通知）
    static let decoderSegments: [(name: String, stages: [String])] = [
        ("prepare", [ProfileStage.decInputAlloc, ProfileStage.decInputFill, ProfileStage.decInputValidate,
                     ProfileStage.decPosFill, ProfileStage.decFeatureProvider]),
        ("predict", [ProfileStage.decPredict]),
        ("after", [ProfileStage.decOutputExtract, ProfileStage.decStepStats, ProfileStage.decAutoregressRead,
                   ProfileStage.decProgressYield]),
    ]

    static let stepsHeader = ["launch", "label", "input", "T", "phase", "rep", "step", "predict_ms"]

    @MainActor
    static func runFromEnvironment() async -> Int32 {
        print("RTF_BENCH_START")
        do {
            let config = try Config.fromEnvironment()
            let (ok, errors) = try await run(config: config)
            print("RTF_BENCH_DONE status=\(errors == 0 ? "ok" : "partial") ok=\(ok) errors=\(errors)")
            return errors == 0 ? 0 : 2
        } catch {
            print("RTF_BENCH_DONE status=failed error=\(error)")
            return 1
        }
    }

    @MainActor
    static func run(config: Config) async throws -> (ok: Int, errors: Int) {
        let fm = FileManager.default
        try fm.createDirectory(at: config.directory, withIntermediateDirectories: true)
        DeviceInfo.enableBatteryMonitoring()
        let iterURL = config.directory.appendingPathComponent("iter_\(config.launch).csv")
        let launchURL = config.directory.appendingPathComponent("launch_\(config.launch).json")
        guard !fm.fileExists(atPath: iterURL.path) else { throw RunError.launchExists(config.launch) }

        // 1. 起動直後: 熱状態が nominal になるまで待つ（上限あり）。待った時間と状態を記録する
        let thermalAtStart = ProcessInfo.processInfo.thermalState
        let waitStart = CFAbsoluteTimeGetCurrent()
        while ProcessInfo.processInfo.thermalState != .nominal,
              CFAbsoluteTimeGetCurrent() - waitStart < config.thermalWaitSeconds {
            try await Task.sleep(nanoseconds: 5_000_000_000)
        }
        let waitedSeconds = CFAbsoluteTimeGetCurrent() - waitStart
        let thermalAfterWait = ProcessInfo.processInfo.thermalState

        // 2. モデルを読み込む（時間は記録するが RTF には入れない）
        let resource = [
            "encoder": FormalEvalConfig.shapeMode.transformerEncoderResourceName(for: config.precision),
            "decoder": FormalEvalConfig.shapeMode.transformerDecoderResourceName(for: config.precision),
            "hifigan": FormalEvalConfig.shapeMode.hifiganResourceName(for: config.precision) ?? "?",
        ]
        var models: [String: MLModel] = [:]
        var loadMs: [String: Double] = [:]
        for role in ["encoder", "decoder", "hifigan"] {
            guard let name = resource[role], let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
                throw FormalEvalRunner.RunError.modelNotFound(resource[role] ?? role)
            }
            let mlConfig = MLModelConfiguration()
            mlConfig.computeUnits = config.units[role]!.mlComputeUnits
            let t0 = CFAbsoluteTimeGetCurrent()
            models[role] = try MLModel(contentsOf: url, configuration: mlConfig)
            loadMs[role] = (CFAbsoluteTimeGetCurrent() - t0) * 1000
        }
        let encoder = models["encoder"]!, decoder = models["decoder"]!, hifigan = models["hifigan"]!

        let launchInfo: [String: Any] = [
            "launch": config.launch, "label": config.label, "precision": config.precision.rawValue,
            "compute_units": config.units.mapValues({ $0.rawValue }),
            "decoder_input": config.padDecoderInput ? "padT" : "grow", "models": resource,
            "shape_mode": FormalEvalConfig.shapeMode.rawValue,
            "waveform_preprocess": FormalEvalConfig.waveformPreprocess.rawValue,
            "names": config.names, "warmups_per_input": config.warmups, "repeats_per_input": config.repeats,
            "started_at": ISO8601DateFormatter().string(from: Date()),
            "thermal_state_at_launch": thermalName(thermalAtStart), "thermal_wait_s": waitedSeconds,
            "thermal_state_after_wait": thermalName(thermalAfterWait),
            "thermal_wait_limit_s": config.thermalWaitSeconds,
            "load_ms": loadMs, "footprint_after_load_mb": FormalEvalRunner.footprintMB(),
            "battery_level": DeviceInfo.batteryLevel, "battery_state": DeviceInfo.batteryStateName,
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
            "device": ["model": DeviceInfo.hardwareModel(), "system": DeviceInfo.systemDescription],
            "timing_scope": "rtf_wall_ms = EncoderRunner.run start .. applyDeemphasis end (excludes wav load, mel, model load, save)",
        ]
        try JSONSerialization.data(withJSONObject: launchInfo, options: [.prettyPrinted, .sortedKeys]).write(to: launchURL)
        print("[RTF] launch=\(config.launch) label=\(config.label) thermal=\(thermalName(thermalAtStart))→"
              + "\(thermalName(thermalAfterWait)) waited=\(Int(waitedSeconds))s load=\(loadMs)")

        if let sweep = config.shapeSweep {
            let (ok, errors) = try await runShapeSweep(config: config, sweep: sweep, encoder: encoder, decoder: decoder)
            let done: [String: Any] = [
                "finished_at": ISO8601DateFormatter().string(from: Date()), "timed_ok": ok, "errors": errors,
                "thermal_state_at_end": thermalName(ProcessInfo.processInfo.thermalState),
                "footprint_peak_mb": footprintPeakMB(),
            ]
            try JSONSerialization.data(withJSONObject: done, options: [.prettyPrinted, .sortedKeys])
                .write(to: config.directory.appendingPathComponent("done_\(config.launch).json"))
            return (ok, errors)
        }

        // 3. 入力ごとに、ウォームアップ W 回 → 本測定 R 回
        var okCount = 0
        var errorCount = 0
        var globalIter = 0
        for (position, name) in config.names.enumerated() {
            let url = config.inputDirectory.appendingPathComponent("\(name).wav")
            var mel: [Float] = []
            var T = 0
            var inputSamples = 0
            do {
                let samples = try AudioFeatureExtractor.loadAudio(from: url)
                let front = AudioFeatureExtractor.extractMelSpectrogram(
                    fromSamples: samples, waveformPreprocess: FormalEvalConfig.waveformPreprocess
                )
                mel = front.mel
                T = front.frameCount
                inputSamples = samples.count
            } catch {
                var row = baseRow(config: config, name: name, position: position)
                row["phase"] = "input"
                row["status"] = "error"
                row["error"] = "\(error)"
                try appendCSV(url: iterURL, header: iterHeader, row: iterHeader.map({ row[$0] ?? "" }))
                errorCount += 1
                continue
            }
            let phases = Array(repeating: "warmup", count: config.warmups) + Array(repeating: "timed", count: config.repeats)
            var repByPhase: [String: Int] = [:]
            for phase in phases {
                let rep = repByPhase[phase, default: 0]
                repByPhase[phase] = rep + 1
                var row = baseRow(config: config, name: name, position: position)
                row["phase"] = phase
                row["rep"] = "\(rep)"
                row["global_iter"] = "\(globalIter)"
                row["T"] = "\(T)"
                row["input_samples"] = "\(inputSamples)"
                row["started_at"] = ISO8601DateFormatter().string(from: Date())
                globalIter += 1
                do {
                    let stepPredictMs = try await measureOnce(
                        mel: mel, T: T, encoder: encoder, decoder: decoder, hifigan: hifigan,
                        padDecoderInput: config.padDecoderInput, profileDecoder: config.profileDecoder, row: &row
                    )
                    if config.profileDecoder {
                        // ステップごとの predict 時間（合成が終わってから書くので、時間には入らない）
                        let stepsURL = config.directory.appendingPathComponent("steps_\(config.launch).csv")
                        for (step, ms) in stepPredictMs.enumerated() {
                            let values = [config.launch, config.label, name, "\(T)", phase, "\(rep)", "\(step)", format(ms)]
                            try appendCSV(url: stepsURL, header: stepsHeader, row: values)
                        }
                    }
                    row["status"] = "ok"
                    if phase == "timed" { okCount += 1 }
                } catch {
                    row["status"] = "error"
                    row["error"] = "\(error)"
                    errorCount += 1
                }
                row["footprint_mb"] = format(FormalEvalRunner.footprintMB())
                row["footprint_peak_mb"] = format(footprintPeakMB())
                row["thermal_state"] = thermalName(ProcessInfo.processInfo.thermalState)
                row["battery_level"] = String(format: "%.2f", DeviceInfo.batteryLevel)
                row["battery_state"] = DeviceInfo.batteryStateName
                row["low_power_mode"] = ProcessInfo.processInfo.isLowPowerModeEnabled ? "1" : "0"
                try appendCSV(url: iterURL, header: iterHeader, row: iterHeader.map({ row[$0] ?? "" }))
                print("[RTF] \(config.label) \(position + 1)/\(config.names.count) \(name) \(phase)#\(rep) T=\(T) "
                      + "wall=\(row["rtf_wall_ms"] ?? "-")ms rtf=\(row["rtf"] ?? "-") thermal=\(row["thermal_state"] ?? "?") "
                      + "\(row["status"] ?? "") \(row["error"] ?? "")")
            }
        }
        // 終わりの印（ホストはこのファイルがあれば起動が最後まで進んだとみなす）
        let done: [String: Any] = [
            "finished_at": ISO8601DateFormatter().string(from: Date()), "timed_ok": okCount, "errors": errorCount,
            "thermal_state_at_end": thermalName(ProcessInfo.processInfo.thermalState),
            "footprint_peak_mb": footprintPeakMB(),
        ]
        try JSONSerialization.data(withJSONObject: done, options: [.prettyPrinted, .sortedKeys])
            .write(to: config.directory.appendingPathComponent("done_\(config.launch).json"))
        return (okCount, errorCount)
    }

    /// 1 回合成して時間を測る。経路は `FormalEvalRunner.synthesize` の推論・後処理部分と同じ（保存はしない）
    /// - Returns: Decoder のステップごとの predict 時間 (ms)
    @discardableResult
    private static func measureOnce(
        mel: [Float], T: Int, encoder: MLModel, decoder: MLModel, hifigan: MLModel, padDecoderInput: Bool,
        profileDecoder: Bool, row: inout [String: String]
    ) async throws -> [Double] {
        let nMels = AudioFeatureExtractor.nMels
        let policy = FormalEvalConfig.shapeMode.transformerInputPolicy
        let decoderPolicy: TransformerInputPolicy = padDecoderInput ? .fixed(targetT: T) : policy

        let t0 = CFAbsoluteTimeGetCurrent()
        let (memory, encMs, _) = try await EncoderRunner(model: encoder, policy: policy)
            .run(mel: mel, frameCount: T, nMels: nMels)
        let t1 = CFAbsoluteTimeGetCurrent()
        let profiler: StageProfiler? = profileDecoder ? StageProfiler() : nil
        profiler?.start(at: t1)
        let (postnet, _, decMs, stepPredictMs, _) = try await DecoderRunner(model: decoder, policy: decoderPolicy)
            .run(memory: memory, frameCount: T, nMels: nMels, onStep: { _ in }, profiler: profiler, collectStepStats: false)
        let t2 = CFAbsoluteTimeGetCurrent()
        let vocoder = try await VocoderRunner(model: hifigan, policy: FormalEvalConfig.shapeMode.inputPolicy)
            .run(postnetOut: postnet, totalFrames: T, nMels: nMels)
        let t3 = CFAbsoluteTimeGetCurrent()
        let wave = AudioFeatureExtractor.applyDeemphasis(vocoder.waveform)
        let t4 = CFAbsoluteTimeGetCurrent()

        let wallMs = (t4 - t0) * 1000
        let audioSec = Double(T * 256) / Double(AudioFeatureExtractor.sampleRate)
        row["rtf_wall_ms"] = format(wallMs)
        row["encoder_wall_ms"] = format((t1 - t0) * 1000)
        row["decoder_wall_ms"] = format((t2 - t1) * 1000)
        row["hifigan_wall_ms"] = format((t3 - t2) * 1000)
        row["deemph_ms"] = format((t4 - t3) * 1000)
        row["encoder_predict_ms"] = format(encMs)
        row["decoder_predict_ms"] = format(decMs)
        row["hifigan_predict_ms"] = format(vocoder.predictMs)
        row["output_samples"] = "\(wave.count)"
        row["audio_sec"] = String(format: "%.6f", audioSec)
        row["rtf"] = String(format: "%.6f", wallMs / 1000 / audioSec)
        // 統計は時間を測り終えてから取る
        row["wave_nonfinite"] = "\(wave.filter({ !$0.isFinite }).count)"
        row["wave_rms"] = String(format: "%.8f", (wave.reduce(0, { $0 + Double($1) * Double($1) }) / Double(max(wave.count, 1))).squareRoot())
        row["wave_peak"] = String(format: "%.8f", Double(wave.map({ abs($0) }).max() ?? 0))
        if let profiler {
            for segment in decoderSegments {
                row["dec_prof_\(segment.name)_ms"] = format(segment.stages.reduce(0, { $0 + profiler.ms($1) }))
            }
            row["dec_prof_span_ms"] = format(profiler.spanMs)
        }
        guard postnet.shape[1].intValue == T, wave.count == T * 256 else {
            throw FormalEvalRunner.RunError.unexpectedLength(T: T, samples: wave.count)
        }
        return stepPredictMs
    }

    // MARK: - Decoder の入力長を固定した計測

    static let shapeHeader = [
        "launch", "label", "order", "input", "seq", "phase", "length", "rep", "predict_ms", "thermal_state",
    ]

    /// 最初の入力の Encoder 出力を固定し、Decoder の入力長 L ごとに predict だけを繰り返し測る。
    /// L フレームの入力は、無音の 1 フレームのあとに入力メルの先頭 L−1 フレームを並べたもの（自己回帰の出力は使わない。
    /// Decoder を一度も呼ばないうちに初回の時間を測るため）。結果は `shape_<launch>.csv` に、計測がすべて終わってから書く
    @MainActor
    private static func runShapeSweep(
        config: Config, sweep: Config.ShapeSweep, encoder: MLModel, decoder: MLModel
    ) async throws -> (ok: Int, errors: Int) {
        let nMels = AudioFeatureExtractor.nMels
        guard let name = config.names.first else { throw FormalEvalConfig.ConfigError.missing("CMLA_RTF_NAMES") }
        let samples = try AudioFeatureExtractor.loadAudio(from: config.inputDirectory.appendingPathComponent("\(name).wav"))
        let front = AudioFeatureExtractor.extractMelSpectrogram(
            fromSamples: samples, waveformPreprocess: FormalEvalConfig.waveformPreprocess
        )
        let T = front.frameCount
        guard T >= sweep.maxLength - 1 else { throw FormalEvalRunner.RunError.unexpectedLength(T: T, samples: samples.count) }
        let (memory, encMs, _) = try await EncoderRunner(model: encoder, policy: FormalEvalConfig.shapeMode.transformerInputPolicy)
            .run(mel: front.mel, frameCount: T, nMels: nMels)
        let frames = [Float](repeating: 0, count: nMels) + Array(front.mel.prefix((sweep.maxLength - 1) * nMels))

        let lengths = sweep.lengths()
        var calls: [DecoderShapeSweeper.Call] = []
        for length in lengths {
            calls.append(.init(phase: "first", length: length, rep: 0))
            calls += (0..<config.warmups).map({ DecoderShapeSweeper.Call(phase: "warmup", length: length, rep: $0) })
            calls += (0..<config.repeats).map({ DecoderShapeSweeper.Call(phase: "timed", length: length, rep: $0) })
        }
        for cycle in 0..<sweep.cycles {
            calls += lengths.map({ DecoderShapeSweeper.Call(phase: "cycle", length: $0, rep: cycle) })
        }
        let sweeper = try DecoderShapeSweeper(
            model: decoder, memory: memory, frames: frames, lengths: lengths, nMels: nMels
        )
        let footprintBefore = FormalEvalRunner.footprintMB()
        let t0 = CFAbsoluteTimeGetCurrent()
        let results = try await sweeper.measure(calls: calls)
        let totalSec = CFAbsoluteTimeGetCurrent() - t0

        let url = config.directory.appendingPathComponent("shape_\(config.launch).csv")
        var text = shapeHeader.joined(separator: ",") + "\n"
        for (seq, sample) in results.enumerated() {
            let values = [config.launch, config.label, sweep.order, name, "\(seq)", sample.call.phase, "\(sample.call.length)",
                          "\(sample.call.rep)", format(sample.predictMs), thermalName(sample.thermal)]
            text += values.map(FormalEvalRunner.escape).joined(separator: ",") + "\n"
        }
        try text.write(to: url, atomically: true, encoding: .utf8)
        let info: [String: Any] = [
            "input": name, "T": T, "order": sweep.order, "lengths": lengths, "max_length": sweep.maxLength,
            "warmups_per_length": config.warmups, "repeats_per_length": config.repeats, "cycles": sweep.cycles,
            "seed": sweep.seed, "encoder_predict_ms": encMs, "calls": results.count, "sweep_seconds": totalSec,
            "footprint_before_mb": footprintBefore, "footprint_after_mb": FormalEvalRunner.footprintMB(),
            "decoder_input": "frame 0 = zeros, frames 1..L-1 = input mel frames 0..L-2 (teacher forcing, no autoregression)",
        ]
        try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
            .write(to: config.directory.appendingPathComponent("shape_\(config.launch).json"))
        print("[RTF] shape sweep \(sweep.order) calls=\(results.count) \(String(format: "%.1f", totalSec))s")
        return (results.count, calls.count - results.count)
    }

    // MARK: - 補助

    private static func baseRow(config: Config, name: String, position: Int) -> [String: String] {
        ["launch": config.launch, "label": config.label, "precision": config.precision.rawValue, "input": name,
         "position_in_launch": "\(position)"]
    }

    private static func appendCSV(url: URL, header: [String], row: [String]) throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: url.path) {
            try (header.joined(separator: ",") + "\n").write(to: url, atomically: true, encoding: .utf8)
        }
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: Data((row.map(FormalEvalRunner.escape).joined(separator: ",") + "\n").utf8))
    }

    private static func format(_ value: Double) -> String { String(format: "%.3f", value) }

    /// プロセスのメモリ使用量の最大値（ledger の phys_footprint の peak、MB）
    static func footprintPeakMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info, { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count), { reboundPointer in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), reboundPointer, &count)
            })
        })
        return status == KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak) / 1_048_576 : -1
    }

    static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    enum RunError: LocalizedError {
        case launchExists(String)
        var errorDescription: String? {
            switch self {
            case .launchExists(let id): return "起動 \(id) の記録が既にある（上書きしない）"
            }
        }
    }
}
