import Foundation
#if os(iOS)
import UIKit
#elseif os(macOS)
import IOKit.ps
#endif

/// 計測の記録に使う端末情報と、計測中のスリープ防止を iOS と macOS で同じ呼び方にまとめる
///
/// 記録する値の名前と書式は iOS で使ってきたものに合わせる（既存の計測結果と並べて読めるようにする）。
enum DeviceInfo {

    /// 機種の識別子（例: iOS は "iPhone18,1"、macOS は "Mac16,6"）
    ///
    /// macOS の `uname` の machine は "arm64" しか返さないので、`hw.model` を読む。
    static func hardwareModel() -> String {
        #if os(macOS)
        var size = 0
        guard sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 0 else { return "unknown" }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname("hw.model", &buffer, &size, nil, 0) == 0 else { return "unknown" }
        return String(decoding: buffer.prefix(while: { $0 != 0 }).map({ UInt8(bitPattern: $0) }), as: UTF8.self)
        #else
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine, { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        })
        #endif
    }

    /// OS の名前と版（例: "iOS 26.1"、"macOS 26.6.2"）
    @MainActor
    static var systemDescription: String {
        #if os(iOS)
        return "\(UIDevice.current.systemName) \(UIDevice.current.systemVersion)"
        #else
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "macOS \(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
        #endif
    }

    /// 電池の残量と状態を読めるようにする（iOS では明示的に有効にする必要がある）
    @MainActor
    static func enableBatteryMonitoring() {
        #if os(iOS)
        UIDevice.current.isBatteryMonitoringEnabled = true
        #endif
    }

    /// 電池残量（0〜1）。読めないときは -1（iOS の `UIDevice.batteryLevel` と同じ扱い）
    @MainActor
    static var batteryLevel: Float {
        #if os(iOS)
        return UIDevice.current.batteryLevel
        #else
        guard let battery = macBatteryDescription(),
              let current = battery[kIOPSCurrentCapacityKey] as? Int,
              let max = battery[kIOPSMaxCapacityKey] as? Int, max > 0 else { return -1 }
        return Float(current) / Float(max)
        #endif
    }

    /// 電池の状態。iOS と同じ名前（unplugged / charging / full / unknown）で返す
    @MainActor
    static var batteryStateName: String {
        #if os(iOS)
        switch UIDevice.current.batteryState {
        case .unplugged: return "unplugged"
        case .charging: return "charging"
        case .full: return "full"
        case .unknown: return "unknown"
        @unknown default: return "unknown"
        }
        #else
        guard let battery = macBatteryDescription() else { return "unknown" }
        let source = battery[kIOPSPowerSourceStateKey] as? String
        if source == kIOPSBatteryPowerValue { return "unplugged" }
        if battery[kIOPSIsChargedKey] as? Bool == true { return "full" }
        if battery[kIOPSIsChargingKey] as? Bool == true { return "charging" }
        // AC 電源につながっているが充電していない（最適化充電で止めている等）は full と同じ扱いにする
        return source == kIOPSACPowerValue ? "full" : "unknown"
        #endif
    }

    #if os(macOS)
    /// 内蔵電池の情報（電池のない Mac では nil）
    private static func macBatteryDescription() -> [String: Any]? {
        guard let snapshot = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let sources = IOPSCopyPowerSourcesList(snapshot)?.takeRetainedValue() as? [CFTypeRef] else { return nil }
        for source in sources {
            guard let description = IOPSGetPowerSourceDescription(snapshot, source)?.takeUnretainedValue() as? [String: Any],
                  description[kIOPSTypeKey] as? String == kIOPSInternalBatteryType else { continue }
            return description
        }
        return nil
    }

    private static var sleepActivity: NSObjectProtocol?
    #endif

    /// 計測中に画面の消灯やスリープで止まらないようにする（プロセスが終わるまで有効）
    @MainActor
    static func preventSleep(reason: String) {
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = true
        #else
        guard sleepActivity == nil else { return }
        sleepActivity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled, .idleDisplaySleepDisabled],
            reason: reason
        )
        #endif
    }
}
