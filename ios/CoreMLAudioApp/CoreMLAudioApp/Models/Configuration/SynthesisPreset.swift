import Foundation

/// 1 回の合成に使う設定（精度・モデルごとの Compute Units・入力の形・前処理）
struct PipelineSetting: Equatable {
    let precision: ModelPrecision
    let encoderUnit: ComputeUnitOption
    let decoderUnit: ComputeUnitOption
    let hifiganUnit: ComputeUnitOption
    let shapeMode: ShapeModeOption
    /// Decoder の入力を T フレームぶん確保して 0 で埋める（`padT`）。false なら 1 ステップごとに伸ばす（`grow`）
    let padDecoderInput: Bool
    let waveformPreprocess: AudioFeatureExtractor.WaveformPreprocess
}

/// 画面で選ぶ合成の構成
///
/// A / B / C / B-padT-cpuAndGPU は卒論の評価（FAD・RTF）の 4 構成と同じ設定にする。
/// 値は `scripts/rtf_official/run_rtf_official.py` の `CONFIGS` と `FormalEvalConfig`（range1・fullInput）に合わせる。
/// `custom` は精度・計算デバイス・shape を自由に組み合わせる（ANE 系など正式評価に入れなかった組み合わせを試す用）。
enum SynthesisPreset: String, CaseIterable, Identifiable {
    case a = "A"
    case b = "B"
    case c = "C"
    case bPadTGPU = "B-padT-cpuAndGPU"
    case custom = "カスタム"

    var id: String { rawValue }

    /// UI テストなどで使う ASCII の識別子
    var identifier: String {
        switch self {
        case .a: return "A"
        case .b: return "B"
        case .c: return "C"
        case .bPadTGPU: return "BpadTcpuAndGPU"
        case .custom: return "custom"
        }
    }

    /// 選択肢に出す短い名前
    var shortName: String {
        switch self {
        case .a: return "A (FP32)"
        case .b: return "B (FP16)"
        case .c: return "C (INT8)"
        case .bPadTGPU: return "B-padT-cpuAndGPU (FP16)"
        case .custom: return "カスタム"
        }
    }

    /// 構成の中身の説明
    var detail: String {
        switch self {
        case .a: return "FP32｜Encoder GPU・Decoder GPU・HiFi-GAN CPU"
        case .b: return "FP16｜Encoder GPU・Decoder CPU・HiFi-GAN GPU"
        case .c: return "INT8｜すべて CPU"
        case .bPadTGPU: return "FP16｜Encoder GPU・Decoder GPU（padT）・HiFi-GAN GPU"
        case .custom: return "精度・計算デバイス・shape を自由に選ぶ"
        }
    }

    /// 正式評価と同じ設定。`custom` は画面で選んだ値から作るので nil
    var setting: PipelineSetting? {
        switch self {
        case .a:
            return PipelineSetting(
                precision: .float32, encoderUnit: .cpuAndGPU, decoderUnit: .cpuAndGPU, hifiganUnit: .cpuOnly,
                shapeMode: .range1, padDecoderInput: true, waveformPreprocess: .fullInput
            )
        case .b:
            return PipelineSetting(
                precision: .float16, encoderUnit: .cpuAndGPU, decoderUnit: .cpuOnly, hifiganUnit: .cpuAndGPU,
                shapeMode: .range1, padDecoderInput: false, waveformPreprocess: .fullInput
            )
        case .c:
            return PipelineSetting(
                precision: .int8, encoderUnit: .cpuOnly, decoderUnit: .cpuOnly, hifiganUnit: .cpuOnly,
                shapeMode: .range1, padDecoderInput: false, waveformPreprocess: .fullInput
            )
        case .bPadTGPU:
            return PipelineSetting(
                precision: .float16, encoderUnit: .cpuAndGPU, decoderUnit: .cpuAndGPU, hifiganUnit: .cpuAndGPU,
                shapeMode: .range1, padDecoderInput: true, waveformPreprocess: .fullInput
            )
        case .custom:
            return nil
        }
    }
}
