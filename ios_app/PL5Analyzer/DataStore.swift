import Foundation

enum DataStoreError: LocalizedError {
    case forbiddenFilename(String)
    case missingSeedResource(String)
    case directoryCreationFailed(String)
    case emptyPayload(String)

    var errorDescription: String? {
        switch self {
        case .forbiddenFilename(let name):
            return "不允许访问的文件名：\(name)"
        case .missingSeedResource(let name):
            return "安装包缺少内置数据文件：\(name)"
        case .directoryCreationFailed(let path):
            return "无法创建本地数据目录：\(path)"
        case .emptyPayload(let name):
            return "拒绝写入空数据文件：\(name)"
        }
    }
}

final class DataStore {
    static let allowedFilenames: Set<String> = [
        "pl5_history.json",
        "pl5_history.csv",
        "pl5_history_full.json",
        "pl5_history_full.csv",
    ]

    private let fileManager = FileManager.default
    private let queue = DispatchQueue(label: "com.wodshi.pl5analyzer.datastore")
    private let dataDirectoryURL: URL

    init() throws {
        guard let appSupport = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else {
            throw DataStoreError.directoryCreationFailed("Application Support")
        }
        let target = appSupport.appendingPathComponent("pl5_data", isDirectory: true)
        if !fileManager.fileExists(atPath: target.path) {
            do {
                try fileManager.createDirectory(at: target, withIntermediateDirectories: true)
            } catch {
                throw DataStoreError.directoryCreationFailed(target.path)
            }
        }
        self.dataDirectoryURL = target
    }

    func seedIfNeeded(bundle: Bundle = .main) throws -> URL {
        try queue.sync {
            let bundleSeedRoot = Self.resolveBundleFolder(named: "pl5_data", in: bundle)
            for name in Self.allowedFilenames.sorted() {
                let destURL = dataDirectoryURL.appendingPathComponent(name)
                if let attrs = try? fileManager.attributesOfItem(atPath: destURL.path),
                   let size = attrs[.size] as? NSNumber,
                   size.int64Value > 0 {
                    continue
                }
                guard let seedRoot = bundleSeedRoot else {
                    throw DataStoreError.missingSeedResource("pl5_data/\(name)")
                }
                let srcURL = seedRoot.appendingPathComponent(name)
                guard fileManager.fileExists(atPath: srcURL.path) else {
                    throw DataStoreError.missingSeedResource(name)
                }
                let raw = try Data(contentsOf: srcURL)
                try raw.write(to: destURL, options: [.atomic])
            }
            return dataDirectoryURL
        }
    }

    func readFile(named filename: String) throws -> Data {
        guard Self.allowedFilenames.contains(filename) else {
            throw DataStoreError.forbiddenFilename(filename)
        }
        return try queue.sync {
            let fileURL = dataDirectoryURL.appendingPathComponent(filename)
            return try Data(contentsOf: fileURL)
        }
    }

    func writeFile(named filename: String, data: Data) throws {
        guard Self.allowedFilenames.contains(filename) else {
            throw DataStoreError.forbiddenFilename(filename)
        }
        guard !data.isEmpty else {
            throw DataStoreError.emptyPayload(filename)
        }
        try queue.sync {
            let fileURL = dataDirectoryURL.appendingPathComponent(filename)
            try data.write(to: fileURL, options: [.atomic])
        }
    }

    /// Validates all entries upfront, stages all temporary files, then commits renames together.
    func writeFilesBatch(_ files: [String: Data]) throws {
        guard !files.isEmpty else {
            throw DataStoreError.emptyPayload("batch")
        }
        for (name, data) in files {
            guard Self.allowedFilenames.contains(name) else {
                throw DataStoreError.forbiddenFilename(name)
            }
            guard !data.isEmpty else {
                throw DataStoreError.emptyPayload(name)
            }
        }

        try queue.sync {
            let batchID = UUID().uuidString
            var staged: [(tmp: URL, dest: URL)] = []
            do {
                for (name, data) in files.sorted(by: { $0.key < $1.key }) {
                    let dest = dataDirectoryURL.appendingPathComponent(name)
                    let tmp = dataDirectoryURL.appendingPathComponent(".\(name).\(batchID).tmp")
                    try data.write(to: tmp, options: [])
                    staged.append((tmp: tmp, dest: dest))
                }
                for item in staged {
                    _ = try fileManager.replaceItemAt(item.dest, withItemAt: item.tmp)
                }
            } catch {
                for item in staged where fileManager.fileExists(atPath: item.tmp.path) {
                    try? fileManager.removeItem(at: item.tmp)
                }
                throw error
            }
        }
    }

    static func resolveBundleFolder(named folderName: String, in bundle: Bundle = .main) -> URL? {
        if let direct = bundle.url(forResource: folderName, withExtension: nil) {
            return direct
        }
        if let resRoot = bundle.resourceURL {
            let candidates = [
                resRoot.appendingPathComponent(folderName, isDirectory: true),
                resRoot.appendingPathComponent("Resources/\(folderName)", isDirectory: true),
            ]
            for url in candidates where FileManager.default.fileExists(atPath: url.path) {
                return url
            }
        }
        return nil
    }
}
