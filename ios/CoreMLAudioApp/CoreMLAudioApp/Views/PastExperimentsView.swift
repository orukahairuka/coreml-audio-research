import SwiftUI

/// 過去の実験（卒論・付録の結果を再現するためのテスト）をまとめた画面
///
/// どれもメイン画面にあったボタンをそのまま移したもの。結果の CSV は `Documents/Result/stability/` などに書かれる。
struct PastExperimentsView: View {
    let viewModel: SynthesisViewModel

    var body: some View {
        ScrollView {
            VStack(spacing: 24) {
                VStack(alignment: .leading, spacing: 8) {
                    Text(viewModel.status)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    if viewModel.isProcessing {
                        ProgressView(value: viewModel.progress)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                experiment(
                    title: "HiFi-GAN 安定性テスト",
                    caption: "shape バリアント × Compute Units を網羅して、出力の飽和・NaN を数える",
                    systemImage: "checklist",
                    identifier: "stabilityTestButton",
                    summary: viewModel.stabilitySummary,
                    csvURL: viewModel.stabilityCsvURL,
                    action: { await viewModel.runStabilityTest() }
                )

                experiment(
                    title: "モデルロード時間計測 (12セル)",
                    caption: "精度 3 × 計算デバイス 4 の初回 / キャッシュ後のロード時間。アプリ起動直後に実行する",
                    systemImage: "timer",
                    identifier: "loadTimingTestButton",
                    summary: viewModel.loadTimingSummary,
                    csvURL: viewModel.loadTimingCsvURL,
                    action: { await viewModel.runLoadTimingTest() }
                )

                experiment(
                    title: "F16 fixed262: cpuAndGPU ↔ all 差分",
                    caption: "同じ入力を cpuAndGPU と all で合成し、出力波形の差を比べる",
                    systemImage: "arrow.left.arrow.right.circle",
                    identifier: "vocoderDiffTestButton",
                    summary: viewModel.diffSummary,
                    csvURL: viewModel.diffCsvURL,
                    action: { await viewModel.runVocoderDiffTest() }
                )
            }
            .padding()
        }
        .navigationTitle("過去の実験")
    }

    private func experiment(
        title: String,
        caption: String,
        systemImage: String,
        identifier: String,
        summary: String?,
        csvURL: URL?,
        action: @escaping () async -> Void
    ) -> some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 8) {
                Text(caption)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Button(
                    action: { Task { await action() } },
                    label: {
                        Label(title, systemImage: systemImage)
                            .frame(maxWidth: .infinity)
                    }
                )
                .buttonStyle(.bordered)
                .disabled(viewModel.isProcessing || viewModel.isRecording)
                .accessibilityIdentifier(identifier)

                if let summary {
                    Text(summary)
                        .font(.caption)
                    if let csvURL {
                        Text("CSV: \(csvURL.lastPathComponent)")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
