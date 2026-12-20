//
//  ContentView.swift
//  CoreMLAudioApp
//
//  Created by Sakurai Erika on 2026/03/21.
//

import SwiftUI

/// デモ用のメイン画面: 入力 → 構成 → 合成・再生 → 処理時間
///
/// 過去の実験（安定性テスト・ロード時間計測・差分テスト）は `PastExperimentsView` に分けてある。
struct ContentView: View {
    @State private var viewModel = SynthesisViewModel()

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 24) {
                    statusSection
                    InputSourceSection(viewModel: viewModel)
                    PresetSection(viewModel: viewModel)
                    actionSection
                    if let result = viewModel.synthesisResult {
                        ResultSection(result: result, preset: viewModel.resultPreset)
                    }
                    if let errorMessage = viewModel.errorMessage {
                        GroupBox {
                            Text(errorMessage)
                                .foregroundStyle(.red)
                                .font(.caption)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .accessibilityIdentifier("errorMessage")
                        }
                    }
                    NavigationLink(
                        destination: { PastExperimentsView(viewModel: viewModel) },
                        label: {
                            Label("過去の実験", systemImage: "archivebox")
                                .frame(maxWidth: .infinity)
                        }
                    )
                    .buttonStyle(.bordered)
                    .disabled(viewModel.isProcessing || viewModel.isRecording)
                }
                .padding()
            }
            .navigationTitle("PronounSE")
        }
        .task({
            // 起動時の環境変数 CMLA_RESPONSE_BENCH=1 のときだけ、通常の画面のまま応答時間を計測して終了する
            guard ResponseBenchConfig.isRequested else { return }
            let code = await ResponseBenchDriver.run(viewModel: viewModel)
            exit(code)
        })
    }

    private var statusSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(viewModel.status)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("synthesisStatus")
            if viewModel.isProcessing {
                ProgressView(value: viewModel.progress)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var actionSection: some View {
        VStack(spacing: 12) {
            Button(
                action: { Task { await viewModel.runSynthesis() } },
                label: {
                    Label("合成して再生", systemImage: "waveform")
                        .frame(maxWidth: .infinity)
                }
            )
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(viewModel.isProcessing || viewModel.isRecording)
            .accessibilityIdentifier("synthesizeButton")

            Button(
                action: { viewModel.playOutput() },
                label: {
                    Label("もう一度再生", systemImage: "play.fill")
                        .frame(maxWidth: .infinity)
                }
            )
            .buttonStyle(.bordered)
            .disabled(!viewModel.canPlay)
        }
    }
}

/// 入力音声の選択（サンプル音声・過去の録音）と録音
private struct InputSourceSection: View {
    let viewModel: SynthesisViewModel

    var body: some View {
        GroupBox("入力音声") {
            VStack(alignment: .leading, spacing: 12) {
                sourceButton(title: "サンプル音声", source: .bundledSample)

                ForEach(viewModel.recordings, id: \.absoluteString) { url in
                    sourceButton(title: url.deletingPathExtension().lastPathComponent, source: .recording(url))
                        .contextMenu(menuItems: {
                            Button(
                                role: .destructive,
                                action: { viewModel.deleteRecording(at: url) },
                                label: { Label("削除", systemImage: "trash") }
                            )
                        })
                }

                if viewModel.isRecording {
                    HStack {
                        Button(
                            action: { viewModel.stopRecording() },
                            label: {
                                Label("停止", systemImage: "stop.circle.fill")
                                    .foregroundStyle(.red)
                            }
                        )
                        Spacer()
                        Text(String(format: "%.1f / %.0f 秒", viewModel.recordingTime, viewModel.maxRecordingDuration))
                            .font(.caption)
                            .monospacedDigit()
                    }
                } else {
                    Button(
                        action: { viewModel.startRecording() },
                        label: {
                            Label("録音", systemImage: "mic.fill")
                                .frame(maxWidth: .infinity)
                        }
                    )
                    .buttonStyle(.bordered)
                    .tint(.red)
                    .disabled(viewModel.isProcessing)
                }
            }
        }
    }

    private func sourceButton(title: String, source: AudioSource) -> some View {
        let isSelected = viewModel.audioSource == source
        return Button(
            action: { viewModel.audioSource = source },
            label: {
                HStack {
                    Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    Text(title)
                        .lineLimit(1)
                    Spacer()
                }
                .contentShape(Rectangle())
            }
        )
        .foregroundStyle(isSelected ? .primary : .secondary)
    }
}

/// 構成の選択。A / B / C は正式評価と同じ設定。カスタムのときだけ精度・計算デバイス・shape を出す
private struct PresetSection: View {
    @Bindable var viewModel: SynthesisViewModel

    var body: some View {
        GroupBox("構成") {
            VStack(alignment: .leading, spacing: 12) {
                Picker("構成", selection: $viewModel.selectedPreset) {
                    ForEach(SynthesisPreset.allCases) { preset in
                        Text(preset.shortName)
                            .tag(preset)
                            .accessibilityIdentifier("preset.\(preset.identifier)")
                    }
                }
                // 5 つの名前が segmented に収まらないので menu にする
                .pickerStyle(.menu)
                .labelsHidden()
                .disabled(viewModel.isProcessing)
                .accessibilityIdentifier("presetPicker")

                Text(viewModel.selectedPreset.detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)

                if viewModel.selectedPreset == .custom {
                    customPickers
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var customPickers: some View {
        VStack(alignment: .leading, spacing: 12) {
            Picker("精度", selection: $viewModel.selectedPrecision) {
                ForEach(ModelPrecision.allCases) { precision in
                    Text(precision.rawValue)
                        .tag(precision)
                        .accessibilityIdentifier("precision.\(precision.rawValue)")
                }
            }
            .pickerStyle(.segmented)
            .disabled(viewModel.isProcessing)
            .accessibilityIdentifier("precisionPicker")

            // 計算デバイス選択 (.menu を明示。default だと iOS 26 で .navigationLink になり
            // Picker ↔ Picker のレンダリング順で選択がコミットされない事象があった)
            Picker("計算デバイス", selection: $viewModel.selectedComputeUnit) {
                ForEach(AppComputeSetting.allCases) { option in
                    Text(option.displayName)
                        .tag(option)
                        .accessibilityIdentifier("computeUnit.\(option.rawValue)")
                }
            }
            .pickerStyle(.menu)
            .disabled(viewModel.isProcessing)
            .accessibilityIdentifier("computeUnitPicker")

            Picker("HiFi-GAN shape", selection: $viewModel.selectedShapeMode) {
                ForEach(ShapeModeOption.allCases) { option in
                    Text(option.displayName)
                        .tag(option)
                        .accessibilityIdentifier("shapeMode.\(option.rawValue)")
                }
            }
            .pickerStyle(.menu)
            .disabled(viewModel.isProcessing)
            .accessibilityIdentifier("shapeModePicker")
        }
    }
}

/// 直近の合成の結果: 構成・推論時間・RTF と、解析結果へのリンク
private struct ResultSection: View {
    let result: SynthesisResult
    let preset: SynthesisPreset?

    var body: some View {
        GroupBox("結果") {
            VStack(alignment: .leading, spacing: 8) {
                row("構成", preset.map({ "\($0.shortName)" }) ?? "-")
                row("推論時間", String(format: "%.0f ms", result.timing.totalPredictMs))
                row("出力の長さ", String(format: "%.2f 秒", result.timing.outputDurationMs / 1000))
                // TimingInfo の RTF は 3 モデルの predict の合計 ÷ 出力の長さ（正式 RTF の wall 時間とは範囲が少し違う）
                row("RTF（推論のみ）", String(format: "%.3f", result.timing.realTimeFactor))
                Text(String(
                    format: "内訳: Encoder %.0f ms・Decoder %.0f ms（%d ステップ）・HiFi-GAN %.0f ms",
                    result.timing.encoderMs, result.timing.decoderTotalMs,
                    result.timing.decoderStepCount, result.timing.hifiganMs
                ))
                .font(.caption)
                .foregroundStyle(.secondary)
                Text("計算デバイス: \(result.computeDisplayName)")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                NavigationLink(
                    destination: { AnalysisView(result: result) },
                    label: {
                        Label("解析結果を表示", systemImage: "chart.bar.xaxis")
                            .frame(maxWidth: .infinity)
                    }
                )
                .buttonStyle(.bordered)
                .padding(.top, 4)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func row(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(value)
                .monospacedDigit()
                .fontWeight(.semibold)
        }
    }
}

#Preview {
    ContentView()
}
