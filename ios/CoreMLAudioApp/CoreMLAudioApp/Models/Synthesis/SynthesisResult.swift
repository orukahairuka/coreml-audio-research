/// 合成パイプラインの入出力データを保持する
struct SynthesisResult {
    /// 合成時の精度設定
    let precision: ModelPrecision
    /// 合成時の compute unit 設定（Encoder。Decoder も別に指定しなければ同じ）
    let computeUnit: ComputeUnitOption
    /// Decoder の compute unit 設定（Encoder と同じ指定なら computeUnit と同じ）
    let decoderComputeUnit: ComputeUnitOption
    /// HiFi-GAN の compute unit 設定（3 モデル同じ指定なら computeUnit と同じ）
    let hifiganComputeUnit: ComputeUnitOption
    /// 入力音声の生波形 (22050 Hz)
    let inputWaveform: [Float]
    /// 合成後の波形 (デエンファシス適用済み)
    let outputWaveform: [Float]
    /// 入力メルスペクトログラム [T_in × nMels] (dB スケール, -80〜0)
    let inputMelSpectrogram: [Float]
    /// 出力メルスペクトログラム [T_out × nMels] (dB スケール, -80〜0)
    let outputMelSpectrogram: [Float]
    let inputFrameCount: Int
    let outputFrameCount: Int
    let nMels: Int
    let sampleRate: Double
    /// パイプライン各ステップのデバッグ統計情報
    let debugInfo: PipelineDebugInfo
    /// CoreML 各段の predict() 所要時間
    let timing: TimingInfo

    /// ファイル名などに使う条件の表記。3 モデル同じ指定なら従来どおり computeUnit の rawValue、
    /// HiFi-GAN だけ別なら `cpuAndNE+hifi-cpuOnly` のように両方を書く（計測モードの compute_units 列と同じ表記）。
    /// Decoder が別なら `cpuAndGPU+dec-cpuOnly` のように Decoder も書く（Encoder と同じものは省く）
    var computeLabel: String {
        let decoderPart = decoderComputeUnit == computeUnit ? "" : "+dec-\(decoderComputeUnit.rawValue)"
        let hifiganPart = hifiganComputeUnit == computeUnit ? "" : "+hifi-\(hifiganComputeUnit.rawValue)"
        return computeUnit.rawValue + decoderPart + hifiganPart
    }

    /// 画面に表示する条件の名前
    var computeDisplayName: String {
        if decoderComputeUnit != computeUnit {
            return "Encoder \(computeUnit.displayName)・Decoder \(decoderComputeUnit.displayName)・HiFi-GAN \(hifiganComputeUnit.displayName)"
        }
        return hifiganComputeUnit == computeUnit
            ? computeUnit.displayName
            : "\(computeUnit.displayName)（HiFi-GAN は \(hifiganComputeUnit.displayName)）"
    }
}
