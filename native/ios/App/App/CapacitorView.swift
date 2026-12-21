import SwiftUI
import UIKit
import Capacitor

public struct CapacitorView: UIViewControllerRepresentable {
    public func makeUIViewController(context: Context) -> CAPBridgeViewController {
        MosquitoNetViewController()
    }

    public func updateUIViewController(_ vc: CAPBridgeViewController, context: Context) {}
}

/// Capacitor's view controller, plus the one native helper the web app calls.
class MosquitoNetViewController: CAPBridgeViewController {
    override func capacitorDidLoad() {
        bridge?.registerPluginInstance(KeepAwakePlugin())
    }
}

/// Station mode leaves the phone listening for a whole night. The web app asks
/// for the screen to stay on (NativeApp.wakeLock in index.html) and this holds
/// the idle timer for it: once the screen locks, iOS stops the microphone.
/// Nothing else: the app declares no background mode, and the web app gives
/// the timer back when listening stops.
@objc(KeepAwakePlugin)
class KeepAwakePlugin: CAPPlugin, CAPBridgedPlugin {
    let identifier = "KeepAwakePlugin"
    let jsName = "KeepAwake"
    let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "set", returnType: CAPPluginReturnPromise)
    ]

    @objc func set(_ call: CAPPluginCall) {
        let on = call.getBool("on", false)
        DispatchQueue.main.async {
            UIApplication.shared.isIdleTimerDisabled = on
            call.resolve(["on": on])
        }
    }
}
