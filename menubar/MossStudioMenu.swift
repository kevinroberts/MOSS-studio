// MOSS Studio menu-bar controller: start/stop the io.github.kevinroberts.moss-studio LaunchAgent and
// show what it's doing. Stop also *disables* the agent in launchd, so it stays off across logins
// and reboots until Start is clicked.
//
// CLI (same code paths, handy for scripts):  MossStudioMenu --status | --start | --stop | --restart | --open-at-login

import AppKit
import ServiceManagement
import SwiftUI

enum Agent {
    static let label = "io.github.kevinroberts.moss-studio"
    static let plist = NSHomeDirectory() + "/Library/LaunchAgents/\(label).plist"
    static let domain = "gui/\(getuid())"
    static let target = "\(domain)/\(label)"
    static let statusURL = URL(string: "http://127.0.0.1:7862/api/status")!
    static let pageURL = URL(string: "http://127.0.0.1:7862/")!
    static let logPath = NSHomeDirectory() + "/Library/Logs/moss-studio.log"

    @discardableResult
    static func launchctl(_ args: [String]) -> (code: Int32, output: String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        p.arguments = args
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        do { try p.run() } catch { return (-1, "\(error)") }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return (p.terminationStatus, String(decoding: data, as: UTF8.self))
    }

    static var isLoaded: Bool { launchctl(["print", target]).code == 0 }

    static var isDisabled: Bool {
        // `print-disabled` lists `"label" => disabled` (or `=> true` on older systems).
        let out = launchctl(["print-disabled", domain]).output
        return out.split(separator: "\n").contains {
            $0.contains("\"\(label)\"") && ($0.contains("disabled") || $0.contains("true"))
        }
    }

    /// Returns nil on success, or an error message.
    static func start() -> String? {
        launchctl(["enable", target])
        if isLoaded { return nil }
        let r = launchctl(["bootstrap", domain, plist])
        return (r.code == 0 || isLoaded) ? nil : "launchctl bootstrap failed (\(r.code)): \(r.output)"
    }

    static func stop() -> String? {
        launchctl(["disable", target])
        if !isLoaded { return nil }
        let r = launchctl(["bootout", target])
        return (r.code == 0 || !isLoaded) ? nil : "launchctl bootout failed (\(r.code)): \(r.output)"
    }

    static func restart() -> String? {
        if !isLoaded { return start() }
        let r = launchctl(["kickstart", "-k", target])
        return r.code == 0 ? nil : "launchctl kickstart failed (\(r.code)): \(r.output)"
    }

    static func fetchStatus() -> ServerStatus? {
        var req = URLRequest(url: statusURL, timeoutInterval: 2)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        let sem = DispatchSemaphore(value: 0)
        var result: ServerStatus?
        URLSession.shared.dataTask(with: req) { data, resp, _ in
            if let data, (resp as? HTTPURLResponse)?.statusCode == 200 {
                result = try? JSONDecoder().decode(ServerStatus.self, from: data)
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 3)
        return result
    }
}

struct ServerStatus: Decodable {
    struct Active: Decodable { let job: String; let mode: String; let done: Int; let total: Int }
    let model_loaded: Bool
    let pending_lines: Int
    let active: Active?
    let waiting_for: String?
}

enum Phase: Equatable {
    case checking, stopped, starting, notResponding
    case idle(modelLoaded: Bool)
    case rendering(done: Int, total: Int, mode: String)
    case waiting(on: String)

    var running: Bool {
        switch self {
        case .idle, .rendering, .waiting, .starting, .notResponding: return true
        default: return false
        }
    }

    var icon: String {
        switch self {
        case .stopped: return "leaf"
        case .rendering: return "leaf.circle.fill"
        case .waiting: return "hourglass"
        case .notResponding: return "exclamationmark.triangle"
        default: return "leaf.fill"
        }
    }

    var summary: String {
        switch self {
        case .checking: return "Checking…"
        case .stopped: return "Stopped (stays off until you start it)"
        case .starting: return "Starting…"
        case .notResponding: return "Running, but not answering yet"
        case .idle(let loaded): return loaded ? "Running · idle, model loaded" : "Running · idle"
        case .waiting(let other): return "Waiting for \(other) to finish"
        case .rendering(let done, let total, let mode):
            return "Rendering \(mode == "dialog" ? "dialog" : "narration"): \(done) of \(total) lines"
        }
    }
}

@MainActor
final class Controller: ObservableObject {
    @Published var phase: Phase = .checking
    @Published var queued = 0
    @Published var working = false
    @Published var lastError: String?
    @Published var openAtLogin = SMAppService.mainApp.status == .enabled
    private var timer: Timer?
    private var startingUntil = Date.distantPast

    init() {
        refresh()
        timer = Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refresh() }
        }
    }

    func refresh() {
        let startingUntil = self.startingUntil
        Task.detached {
            let loaded = Agent.isLoaded
            let status = loaded ? Agent.fetchStatus() : nil
            await MainActor.run {
                if !loaded {
                    self.phase = .stopped
                } else if let s = status {
                    self.queued = s.pending_lines
                    if let other = s.waiting_for {
                        self.phase = .waiting(on: other)
                    } else if let a = s.active {
                        self.phase = .rendering(done: a.done, total: a.total, mode: a.mode)
                    } else {
                        self.phase = .idle(modelLoaded: s.model_loaded)
                    }
                } else {
                    self.phase = Date() < startingUntil ? .starting : .notResponding
                }
            }
        }
    }

    private func perform(_ action: @escaping @Sendable () -> String?) {
        working = true
        lastError = nil
        Task.detached {
            let err = action()
            await MainActor.run {
                self.working = false
                self.lastError = err
                self.refresh()
            }
        }
    }

    func start() {
        startingUntil = Date().addingTimeInterval(15)
        phase = .starting
        perform { Agent.start() }
    }

    func stop() {
        var progress: String?
        if case .rendering(let done, let total, _) = phase { progress = "It has finished \(done) of \(total) lines." }
        if case .waiting(let other) = phase { progress = "It has work waiting for \(other)." }
        if let progress {
            NSApp.activate(ignoringOtherApps: true)
            let alert = NSAlert()
            alert.messageText = "Stop MOSS Studio with work unfinished?"
            alert.informativeText = "\(progress) Stopping cancels all jobs in progress."
            alert.addButton(withTitle: "Stop")
            alert.addButton(withTitle: "Keep Running")
            if alert.runModal() != .alertFirstButtonReturn { return }
        }
        perform { Agent.stop() }
    }

    func restart() {
        startingUntil = Date().addingTimeInterval(15)
        phase = .starting
        perform { Agent.restart() }
    }

    func toggleOpenAtLogin() {
        do {
            if SMAppService.mainApp.status == .enabled {
                try SMAppService.mainApp.unregister()
            } else {
                try SMAppService.mainApp.register()
            }
        } catch {
            lastError = "Open at Login: \(error.localizedDescription)"
        }
        openAtLogin = SMAppService.mainApp.status == .enabled
    }
}

struct MenuContent: View {
    @ObservedObject var c: Controller

    var body: some View {
        Text(c.phase.summary)
        if c.queued > 0, case .rendering = c.phase {
            Text("\(c.queued) line\(c.queued == 1 ? "" : "s") waiting in the queue")
        }
        if let err = c.lastError { Text(err) }
        Divider()
        if c.phase.running {
            Button("Stop Server") { c.stop() }.disabled(c.working)
            Button("Restart Server") { c.restart() }.disabled(c.working)
        } else {
            Button("Start Server") { c.start() }.disabled(c.working || c.phase == .checking)
        }
        Divider()
        Button("Open MOSS Studio") { NSWorkspace.shared.open(Agent.pageURL) }
            .disabled(!c.phase.running)
        Button("Show Log") { NSWorkspace.shared.open(URL(fileURLWithPath: Agent.logPath)) }
        Divider()
        Toggle("Open Menu at Login", isOn: Binding(get: { c.openAtLogin }, set: { _ in c.toggleOpenAtLogin() }))
        Button("Quit Menu (server keeps its state)") { NSApp.terminate(nil) }
    }
}

struct MossStudioMenuApp: App {
    @StateObject private var controller = Controller()

    var body: some Scene {
        MenuBarExtra {
            MenuContent(c: controller)
        } label: {
            Image(systemName: controller.phase.icon)
                .accessibilityLabel("MOSS Studio: \(controller.phase.summary)")
        }
        .menuBarExtraStyle(.menu)
    }
}

@main
enum Entry {
    static func main() {
        let args = CommandLine.arguments.dropFirst()
        guard let cmd = args.first else {
            MossStudioMenuApp.main()
            return
        }
        var err: String?
        switch cmd {
        case "--start": err = Agent.start()
        case "--stop": err = Agent.stop()
        case "--restart": err = Agent.restart()
        case "--open-at-login":
            do { try SMAppService.mainApp.register() } catch { err = "Open at Login: \(error.localizedDescription)" }
        case "--status": break
        default:
            FileHandle.standardError.write(Data("usage: MossStudioMenu [--status|--start|--stop|--restart|--open-at-login]\n".utf8))
            exit(2)
        }
        if let err { FileHandle.standardError.write(Data((err + "\n").utf8)); exit(1) }
        let loaded = Agent.isLoaded
        var line = "loaded=\(loaded) disabled=\(Agent.isDisabled)"
        if loaded, let s = Agent.fetchStatus() {
            line += " model_loaded=\(s.model_loaded) pending=\(s.pending_lines)"
            if let other = s.waiting_for { line += " waiting_for=\"\(other)\"" }
            if let a = s.active { line += " active=\(a.job) \(a.done)/\(a.total)" }
        } else if loaded {
            line += " http=no-answer"
        }
        print(line)
    }
}
