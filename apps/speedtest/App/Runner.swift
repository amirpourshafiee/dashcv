import SwiftUI

struct PairFile: Codable { let pair: Int; let a: String; let b: String }
struct PairResult: Codable { let pair: Int; let ms: Double; let points: Matches; let rounds: [Double] }
struct MethodResult: Codable, Identifiable { let name: String; let ms: Double; let openMs: Double; let error: String?; let pairs: [PairResult]; var id: String { name } }
struct Report: Codable { let photos: String; let device: String; let system: String; let cores: Int; let library: String; let date: Date; let heatBefore: String; let heatAfter: String; let methods: [MethodResult] }

func heat() -> String { switch ProcessInfo.processInfo.thermalState { case .nominal: "normal"; case .fair: "warm"; case .serious: "hot"; case .critical: "very hot"; @unknown default: "unknown" } }
func model() -> String { var s = utsname(); uname(&s); return withUnsafeBytes(of: &s.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) } }

@MainActor final class Runner: ObservableObject {
    @Published var results: [MethodResult] = []; @Published var status = "Close other apps, plug the device in, and let it cool down first."; @Published var running = false; @Published var file: URL?

    nonisolated static func methods(_ w: Int, _ h: Int) -> [(String, () throws -> (Photo, Photo) throws -> Matches)] {
        var m: [(String, () throws -> (Photo, Photo) throws -> Matches)] = []
        m.append(("DASH, one look, graphics chip", { let d = try Dash(threads: 0, embedded: false, everything: false, chip: true); return d.match }))
        m.append(("DASH, embedded, graphics chip", { let d = try Dash(threads: 0, embedded: true, everything: false, chip: true); return d.match }))
        m.append(("DASH, everything on, graphics chip", { let d = try Dash(threads: 0, embedded: false, everything: true, chip: true); return d.match }))
        m.append(("DASH, embedded, all cores", { let d = try Dash(threads: 0, embedded: true, everything: false); return d.match }))
        for s in LomaSetting.all.prefix(3) { m.append(("LoMa \(s.name), Core ML", { let l = try Loma(s, width: w, height: h, threads: 0, coreML: true); return l.match })) }
        m.append(("XFeat + LighterGlue 1024, Core ML", { let x = try XFeat(.lighterglue, points: 1024, threads: 0, coreML: true); return x.match }))
        return m
    }

    func start(limit: Int = .max) {
        running = true; results = []; file = nil; UIApplication.shared.isIdleTimerDisabled = true
        Task.detached(priority: .userInitiated) { await self.work(limit) }
    }
    nonisolated func work(_ limit: Int) async {
        do {
            let list = try JSONDecoder().decode([PairFile].self, from: Data(contentsOf: Bundle.main.url(forResource: "pairs", withExtension: "json", subdirectory: "Data")!)).prefix(limit)
            let photos = try list.map { (try load($0.a), try load($0.b)) }, before = heat(); var all: [MethodResult] = []
            // Everything is opened first and stays open. Then two rounds, the second in the opposite order, so that heat falls on each method alike.
            var open: [(name: String, f: (Photo, Photo) throws -> Matches, openMs: Double)] = [], times: [String: [[Double]]] = [:], points: [String: [Matches]] = [:]
            for (name, make) in Runner.methods(photos[0].0.width, photos[0].0.height) {
                await MainActor.run { self.status = "Opening \(name)" }
                do { let t = ContinuousClock.now, f = try make(); open.append((name, f, ms(t))) } catch { all.append(MethodResult(name: name, ms: 0, openMs: 0, error: "\(error)", pairs: [])) }
            }
            for round in 0..<2 {
                for m in round == 0 ? open : open.reversed() {
                    await MainActor.run { self.status = "Round \(round + 1) of 2: \(m.name)" }
                    do {
                        for i in photos.prefix(2) { _ = try m.f(i.0, i.1) }  // to warm up, not counted
                        var t: [Double] = [], r: [Matches] = []
                        for i in photos { let s = ContinuousClock.now, x = try autoreleasepool { try m.f(i.0, i.1) }; t.append(ms(s)); r.append(x) }
                        times[m.name, default: []].append(t); points[m.name] = r
                    } catch { all.removeAll { $0.name == m.name }; times[m.name] = nil; all.append(MethodResult(name: m.name, ms: 0, openMs: m.openMs, error: "\(error)", pairs: [])) }
                    if let t = times[m.name], let p = points[m.name], !all.contains(where: { $0.name == m.name && $0.error != nil }) {
                        let r = list.enumerated().map { (i, q) in PairResult(pair: q.pair, ms: t.map { $0[i] }.reduce(0, +) / Double(t.count), points: p[i], rounds: t.map { $0[i] }) }
                        let s: [Double] = r.map(\.ms).sorted(), middle: Double = (s[(s.count - 1) / 2] + s[s.count / 2]) / 2; all.removeAll { $0.name == m.name }; all.append(MethodResult(name: m.name, ms: middle, openMs: m.openMs, error: nil, pairs: r))
                    }
                    let now = open.compactMap { o in all.first { $0.name == o.name } } + all.filter { a in !open.contains { $0.name == a.name } }; all = now; await MainActor.run { self.results = now }
                    try? await Task.sleep(for: .seconds(limit < 5 ? 0 : 3))  // a short rest, so that heat from one does not slow the next
                }
            }
            let system = await MainActor.run { UIDevice.current.systemName + " " + UIDevice.current.systemVersion }
            let report = Report(photos: list.first?.a ?? "", device: model(), system: system, cores: ProcessInfo.processInfo.activeProcessorCount, library: String(cString: dashsdk_build_info()), date: .now, heatBefore: before, heatAfter: heat(), methods: all)
            let e = JSONEncoder(); e.dateEncodingStrategy = .iso8601; let url = URL.documentsDirectory.appending(path: "dash-speed.json"); try e.encode(report).write(to: url)
            await MainActor.run { self.status = "Done on \(report.device), \(report.system). Heat: \(before) before, \(report.heatAfter) after."; self.file = url }
            print("SPEEDTEST DONE \(url.path)")
        } catch { let e = "\(error)"; await MainActor.run { self.status = "Stopped: \(e)" }; print("SPEEDTEST FAILED \(e)") }
        await MainActor.run { self.running = false; UIApplication.shared.isIdleTimerDisabled = false }
    }
    nonisolated private func ms(_ t: ContinuousClock.Instant) -> Double { let d = ContinuousClock.now - t; return Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15 }
}
