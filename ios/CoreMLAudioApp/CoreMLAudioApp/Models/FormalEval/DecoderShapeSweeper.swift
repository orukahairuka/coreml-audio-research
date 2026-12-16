import CoreML
import Foundation

/// 調査用: Decoder の入力長を固定して predict だけを繰り返し測る（自己回帰はしない）
///
/// `RTFBenchRunner` の `CMLA_RTF_SHAPE_SWEEP` から使う。Encoder の出力（memory）は 1 回だけ作って使い回し、
/// 長さ L ごとに入力（decoder_input [1, L, nMels] と pos [1, L]）をあらかじめ作っておく。
/// 1 回の計測は `predict` の呼び出しだけ（`DecoderRunner` の predict 区間と同じ測り方）。
nonisolated final class DecoderShapeSweeper {
    struct Call {
        let phase: String
        let length: Int
        let rep: Int
    }

    struct Sample {
        let call: Call
        let predictMs: Double
        let thermal: ProcessInfo.ThermalState
    }

    private let model: MLModel
    private let inputs: [Int: MLFeatureProvider]

    /// - Parameters:
    ///   - frames: 長さ L の入力に使うフレーム（先頭から L 個を使う）。[maxLength × nMels] の行優先
    init(model: MLModel, memory: MLMultiArray, frames: [Float], lengths: [Int], nMels: Int) throws {
        self.model = model
        var inputs: [Int: MLFeatureProvider] = [:]
        for length in lengths {
            let decoderInput = try ModelInputArray.zeros(shape: [1, length, nMels], dataType: .float32)
            try ModelInputArray.copyFloat32(frames, count: length * nMels, into: decoderInput, name: "Decoder input")
            let pos = try MLMultiArray(shape: [1, length as NSNumber], dataType: .int32)
            for i in 0..<length {
                pos[i] = NSNumber(value: Int32(i + 1))
            }
            inputs[length] = try MLDictionaryFeatureProvider(dictionary: [
                "memory": MLFeatureValue(multiArray: memory),
                "decoder_input": MLFeatureValue(multiArray: decoderInput),
                "pos": MLFeatureValue(multiArray: pos),
            ])
        }
        self.inputs = inputs
    }

    /// 計画どおりの順番で predict を呼ぶ。合成の経路（`DecoderRunner`）と同じく、メインアクターの外で同期版を呼ぶ
    @concurrent func measure(calls: [Call]) async throws -> [Sample] {
        var samples: [Sample] = []
        samples.reserveCapacity(calls.count)
        for call in calls {
            guard let input = inputs[call.length] else { continue }
            let t0 = CFAbsoluteTimeGetCurrent()
            let output = try model.predictSynchronously(from: input)
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000
            guard output.featureValue(for: "mel_out")?.multiArrayValue?.shape[1].intValue == call.length else {
                throw AudioSynthesizer.SynthesisError.decoderFailed
            }
            samples.append(Sample(call: call, predictMs: ms, thermal: ProcessInfo.processInfo.thermalState))
        }
        return samples
    }
}
