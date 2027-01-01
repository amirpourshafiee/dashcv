import CoreGraphics
import Foundation
import ImageIO

struct Photo { let width: Int, height: Int; let gray: [UInt8]; let mean: [Float]; let rgb: [UInt8] }  // DASH takes gray, XFeat the mean of red, green and blue, LoMa all three
struct Failure: Error, CustomStringConvertible { let description: String; init(_ d: String) { description = d } }
typealias Matches = [[Float]]  // xa ya xb yb, pixels, first pixel's centre at 0

func load(_ name: String) throws -> Photo {
    guard let url = Bundle.main.url(forResource: name, withExtension: "png", subdirectory: "Data"), let s = CGImageSourceCreateWithURL(url as CFURL, nil), let i = CGImageSourceCreateImageAtIndex(s, 0, nil),
          let data = i.dataProvider?.data as Data?, i.bitsPerComponent == 8, i.bitsPerPixel >= 24 else { throw Failure("Could not read the photo \(name)") }
    // The file's own bytes, not a drawn copy, so that no color conversion changes them
    let w = i.width, h = i.height, step = i.bitsPerPixel / 8; var gray = [UInt8](repeating: 0, count: w * h), mean = [Float](repeating: 0, count: w * h), rgb = [UInt8](repeating: 0, count: 3 * w * h)
    let row = i.bytesPerRow
    data.withUnsafeBytes { (p: UnsafeRawBufferPointer) -> Void in
        for y in 0..<h {
            for x in 0..<w {
                let q: Int = y * row + x * step, k: Int = y * w + x
                let r = Int(p[q]), g = Int(p[q + 1]), b = Int(p[q + 2])
                let v: Int = 4899 * r + 9617 * g + 1868 * b + 8192  // the usual weights; within 1 of OpenCV's rounding
                gray[k] = UInt8(v >> 14)
                mean[k] = Float(r + g + b) / 3
                rgb[3 * k] = p[q]; rgb[3 * k + 1] = p[q + 1]; rgb[3 * k + 2] = p[q + 2]
            }
        }
    }
    return Photo(width: w, height: h, gray: gray, mean: mean, rgb: rgb)
}

final class Dash {
    private var context: OpaquePointer?
    init(threads: Int, embedded: Bool, everything: Bool, chip: Bool = false) throws {
        var c = dashsdk_config(); try Dash.check(dashsdk_config_init(&c, MemoryLayout<dashsdk_config>.size)); c.threads = Int32(threads); if embedded { try Dash.check(dashsdk_config_embedded(&c)) }; c.gpu = chip ? 1 : 0
        if everything { c.grow = 1; c.saddles = 1; c.max_keypoints = 16384 }
        try Dash.check(dashsdk_context_new(&c, &context))
    }
    deinit { dashsdk_context_free(context) }
    static func check(_ s: dashsdk_status) throws { if s != DASHSDK_OK { throw Failure(String(cString: dashsdk_status_text(s))) } }
    func match(_ a: Photo, _ b: Photo) throws -> Matches {
        var m: OpaquePointer?; defer { dashsdk_matches_free(m) }
        try a.gray.withUnsafeBufferPointer { p in try b.gray.withUnsafeBufferPointer { q in
            var x = dashsdk_image(data: p.baseAddress, width: Int32(a.width), height: Int32(a.height), stride: 0), y = dashsdk_image(data: q.baseAddress, width: Int32(b.width), height: Int32(b.height), stride: 0)
            try Dash.check(dashsdk_match_images(context, &x, &y, nil, &m, nil, nil))
        } }
        let n = dashsdk_matches_count(m); guard n > 0, let p = dashsdk_matches_points(m) else { return [] }
        var out = Matches(); out.reserveCapacity(n)
        for i in 0..<n { let q = p[i]; out.append([q.xa, q.ya, q.xb, q.yb]) }
        return out
    }
}

final class XFeat {
    enum Matcher { case nearest, lighterglue }
    private let handle: OpaquePointer
    init(_ matcher: Matcher, points: Int, threads: Int, coreML: Bool) throws {
        let fixed = coreML && matcher == .lighterglue
        func path(_ file: String) throws -> String { guard let p = Bundle.main.path(forResource: file, ofType: "onnx", inDirectory: "Data") else { throw Failure("\(file) is missing") }; return p }
        var e = [CChar](repeating: 0, count: 256)
        guard let h = xfeat_new(try path("xfeat"), try path(matcher == .nearest ? "nearest" : fixed ? "lighterglue_\(points)" : "lighterglue"), matcher == .nearest ? 0 : fixed ? 2 : 1, Int32(points), Int32(threads), coreML ? 1 : 0, fixed ? 1 : 0, &e) else { throw Failure(String(cString: e)) }
        handle = h
    }
    deinit { xfeat_free(handle) }
    func match(_ a: Photo, _ b: Photo) throws -> Matches {
        var out = [Float](repeating: 0, count: 4 * 4096), e = [CChar](repeating: 0, count: 256); let n = Int(xfeat_match(handle, a.mean, b.mean, Int32(a.width), Int32(a.height), &out, &e))
        if n < 0 { throw Failure(String(cString: e)) }
        var r = Matches(); r.reserveCapacity(n)
        for i in 0..<n { r.append(Array(out[(4 * i)..<(4 * i + 4)])) }
        return r
    }
}

struct LomaSetting { let name: String; let points: Int, layers: Int, find: Int, describe: Int
    static let all = [LomaSetting(name: "pico", points: 512, layers: 3, find: 160, describe: 112), LomaSetting(name: "nano", points: 512, layers: 3, find: 224, describe: 160), LomaSetting(name: "micro", points: 512, layers: 3, find: 320, describe: 224),
                      LomaSetting(name: "tiny", points: 512, layers: 3, find: 512, describe: 336), LomaSetting(name: "small", points: 1024, layers: 9, find: 640, describe: 448)]
}

final class Loma {
    private let handle: OpaquePointer, width: Int, height: Int
    init(_ s: LomaSetting, width: Int, height: Int, threads: Int, coreML: Bool) throws {
        self.width = width; self.height = height
        func path(_ file: String) throws -> String { guard let p = Bundle.main.path(forResource: file, ofType: "onnx", inDirectory: "Data") else { throw Failure("\(file) is missing") }; return p }
        var e = [CChar](repeating: 0, count: 256)
        guard let h = loma_new(try path("loma_find"), try path("loma_describe"), try path("loma_match_\(s.layers)"), Int32(s.points), Int32(s.find), Int32(s.describe), Int32(width), Int32(height), Int32(threads), coreML ? 1 : 0, &e) else { throw Failure(String(cString: e)) }
        handle = h
    }
    deinit { loma_free(handle) }
    func match(_ a: Photo, _ b: Photo) throws -> Matches {
        guard a.width == width, a.height == height, b.width == width, b.height == height else { throw Failure("LoMa was opened for another photo size") }
        var out = [Float](repeating: 0, count: 4 * 1024), e = [CChar](repeating: 0, count: 256); let n = Int(loma_match(handle, a.rgb, b.rgb, &out, &e))
        if n < 0 { throw Failure(String(cString: e)) }
        var r = Matches(); r.reserveCapacity(n)
        for i in 0..<n { r.append(Array(out[(4 * i)..<(4 * i + 4)])) }
        return r
    }
}
