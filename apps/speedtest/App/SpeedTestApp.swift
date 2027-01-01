import SwiftUI

@main struct SpeedTestApp: App {
    @StateObject private var runner = Runner()
    var body: some Scene { WindowGroup { ContentView(runner: runner).task {
        if let n = ProcessInfo.processInfo.environment["SPEEDTEST_PAIRS"].flatMap(Int.init) { runner.start(limit: n) }  // used by the automated run
    } } }
}

struct ContentView: View {
    @ObservedObject var runner: Runner
    var body: some View {
        NavigationStack {
            List {
                Section { Text(runner.status)
                    Button(runner.running ? "Running…" : "Start the test") { runner.start() }.disabled(runner.running)
                    if let f = runner.file { ShareLink("Share the result", item: f) }
                } footer: { Text("Test 3: DASH next to LoMa. 20 phone photo pairs, 24 methods. Takes several minutes; keep the app open.") }
                if !runner.results.isEmpty {
                    Section("Time per pair, middle value") {
                        ForEach(runner.results) { r in
                            HStack { Text(r.name).fontWeight(r.name.hasPrefix("DASH") ? .semibold : .regular); Spacer(); Text(r.error == nil ? "\(r.ms, specifier: "%.0f") ms" : "failed").monospacedDigit().foregroundStyle(r.error == nil ? Color.primary : Color.red) }
                                .accessibilityElement(children: .combine)
                        }
                    }
                }
            }.navigationTitle("DASH speed test")
        }
    }
}
