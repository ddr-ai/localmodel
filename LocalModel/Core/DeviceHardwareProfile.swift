import Foundation
import Darwin

#if canImport(OSLog)
import os
#endif

/// Hardware profile and real-time unified memory telemetry tuned for iPhone 14 Pro Max (A16 Bionic, 6 GB RAM, iOS 27).
struct DeviceHardwareProfile: Sendable {
    let machineIdentifier: String
    let marketingName: String
    let osVersionString: String
    let totalRAMBytes: UInt64
    let processorCount: Int
    let isIPhone14ProMax: Bool

    var totalRAMGiB: Double {
        Double(totalRAMBytes) / (1024.0 * 1024.0 * 1024.0)
    }

    /// Optimal generation threads (performance cores + partial efficiency cores without memory-bus contention).
    var recommendedGenerationThreads: Int32 {
        if isIPhone14ProMax || processorCount == 6 {
            return 4
        }
        return Int32(max(2, min(6, processorCount - 2)))
    }

    /// Optimal prompt-processing batch threads.
    var recommendedBatchThreads: Int32 {
        if isIPhone14ProMax || processorCount == 6 {
            return 5
        }
        return Int32(max(2, min(8, processorCount - 1)))
    }

    static var current: DeviceHardwareProfile {
        let id = Self.readMachineIdentifier()
        let ram = ProcessInfo.processInfo.physicalMemory
        let cores = ProcessInfo.processInfo.processorCount
        let osVer = ProcessInfo.processInfo.operatingSystemVersion
        let osString = "iOS \(osVer.majorVersion).\(osVer.minorVersion).\(osVer.patchVersion)"
        let name = Self.mapMachineName(id: id, ramBytes: ram)
        let is14PM = (id == "iPhone15,3") || name.contains("iPhone 14 Pro Max")
        return DeviceHardwareProfile(
            machineIdentifier: id,
            marketingName: name,
            osVersionString: osString,
            totalRAMBytes: ram,
            processorCount: cores,
            isIPhone14ProMax: is14PM
        )
    }

    /// Real-time memory still available before iOS Jetsam limit is reached.
    static func availableMemoryBytes() -> UInt64 {
        #if os(iOS)
        let avail = os_proc_available_memory()
        if avail > 0 {
            return UInt64(avail)
        }
        #endif
        // Fallback conservative estimate (~62% of physical RAM)
        return UInt64(Double(ProcessInfo.processInfo.physicalMemory) * 0.62)
    }

    enum ModelFitTier: String, Codable, Sendable {
        case optimal = "Optimal for iPhone 14 Pro Max"
        case highCapacity = "Fits (Extended Memory)"
        case tightFit = "Tight Fit (Close Background Apps)"
        case exceedsRAM = "Exceeds 6 GB Unified RAM"

        var shortBadge: String {
            switch self {
            case .optimal: return "Optimal • Metal Fast"
            case .highCapacity: return "Fits 6 GB RAM"
            case .tightFit: return "Tight RAM Fit"
            case .exceedsRAM: return "Too Large (>RAM)"
            }
        }
    }

    func evaluateModelFit(fileSizeBytes: Int64) -> ModelFitTier {
        guard fileSizeBytes > 0 else { return .highCapacity }
        let totalGiB = totalRAMGiB
        let sizeGiB = Double(fileSizeBytes) / (1024.0 * 1024.0 * 1024.0)

        // On 6 GB devices (iPhone 14 Pro Max):
        // - <= 2.6 GiB leaves ample headroom for Metal buffers + large 8K-32K Q8_0 KV cache
        // - <= 3.6 GiB runs well with increased-memory-limit entitlement & Q8_0/Q4_0 KV cache
        // - <= 4.3 GiB tight fit (requires closing background apps, 2K-4K KV cache)
        // - > 4.3 GiB risks Jetsam termination on 6 GB RAM
        let optimalCeiling = totalGiB * 0.44
        let extendedCeiling = totalGiB * 0.60
        let tightCeiling = totalGiB * 0.72

        if sizeGiB <= optimalCeiling {
            return .optimal
        } else if sizeGiB <= extendedCeiling {
            return .highCapacity
        } else if sizeGiB <= tightCeiling {
            return .tightFit
        } else {
            return .exceedsRAM
        }
    }

    private static func readMachineIdentifier() -> String {
        var systemInfo = utsname()
        uname(&systemInfo)
        let machineMirror = Mirror(reflecting: systemInfo.machine)
        let identifier = machineMirror.children.reduce(into: "") { result, element in
            guard let value = element.value as? Int8, value != 0 else { return }
            result.append(Character(UnicodeScalar(UInt8(value))))
        }
        return identifier.isEmpty ? "iPhone15,3" : identifier
    }

    private static func mapMachineName(id: String, ramBytes: UInt64) -> String {
        let map: [String: String] = [
            "iPhone15,3": "iPhone 14 Pro Max",
            "iPhone15,2": "iPhone 14 Pro",
            "iPhone14,7": "iPhone 14",
            "iPhone14,8": "iPhone 14 Plus",
            "iPhone16,1": "iPhone 15 Pro",
            "iPhone16,2": "iPhone 15 Pro Max",
            "iPhone17,1": "iPhone 16 Pro",
            "iPhone17,2": "iPhone 16 Pro Max",
            "iPhone18,1": "iPhone 17 Pro",
            "iPhone18,2": "iPhone 17 Pro Max"
        ]
        if let known = map[id] {
            return known
        }
        let gib = Int(round(Double(ramBytes) / (1024.0 * 1024.0 * 1024.0)))
        return "iPhone (\(id), \(gib) GB RAM)"
    }
}
