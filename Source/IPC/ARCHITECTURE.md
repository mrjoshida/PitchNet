# Spec 1: Local HTTP Control Bridge (`Source/IPC/`)

## Scope & Isolation
All fork-specific IPC code lives strictly under `Source/IPC/` so upstream PR candidates (Spec 2 Ghost-Note Overlays, Spec 3 Multi-Region Capture) remain clean and decoupled. `PluginProcessor.h/.cpp` only holds a `std::unique_ptr<pitchnet::ipc::ProcessorIpcBridge>` member and forwards lifecycle hooks (`updateTrackProperties`, `prepareToPlay`, and destructor teardown).

## Components
1. `httplib.h` - Vendored single-header `cpp-httplib` (MIT license), bound strictly to `127.0.0.1` on an OS-assigned ephemeral port (`bind_to_any_port("127.0.0.1")` + `listen_after_bind()`).
2. `IpcTypes.h` - Instance descriptor metadata struct (`uuid`, `pid`, `port`, `track_name`, `format`, `sample_rate`), scale name mapping, and `juce::JSON` helpers.
3. `IpcBridgeHost.h` - Abstract host adapter interface decouples HTTP/JSON routing and `NoteEditEngine` from `PitchNetAudioProcessor`, enabling deterministic unit and integration testing without a live DAW or ONNX runtime.
4. `NoteEditEngine.h/.cpp` - Message-thread inspection and undoable mutation engine operating on `Project&` and `PitchUndoManager&`:
   - `buildStateJson()` / `buildNotesJson()` matching Spec 1 schemas verbatim.
   - `applyEditBatch()` supporting `move_pitch`, `scale_drift`, `shift_formant`, `set_gain`, `split_at`, and `merge_ids`, bundled into a single `IpcEditUndoAction` on `PitchUndoManager` so each HTTP batch is one atomic `Cmd+Z` step.
   - `applyQuantize()` supporting scale-aware `scale_pcs`, `center_pct` (0..100), and `drift_pct` (0..100 drift reduction, `pitchDrift = 1.0 - drift_pct/100`), committed via `IpcQuantizeUndoAction`.
   - Both undo actions override `ownsProjectContext()` and `belongsToContext(regionKey)` so track undo managers keep them intact across editor open/close cycles and prune them cleanly when an ARA modification is deleted.
   - Rebuilds F0/base curves (`PitchCurveProcessor::rebuildBaseFromNotes`), marks dirty render ranges (`Project::markNoteEditDirtyRange`), and invokes the host's resynthesis/UI refresh callback.
5. `HttpControlBridge.h/.cpp` - Owns the background `cpp-httplib` listener thread (with `CPPHTTPLIB_USE_POLL` on non-Windows hosts to avoid `FD_SETSIZE` failures and `keep_alive_max_count(1)` to eliminate unread-body keep-alive request smuggling), atomic `/tmp/pitchnet/instances/<uuid>.json` descriptor creation/update/removal (with `PITCHNET_IPC_DIR` override for isolated tests and POSIX `0700`/non-group-world-writable directory checks), and shutdown-safe `juce::MessageManager::callAsync` marshalling.
6. `ProcessorIpcBridge.h/.cpp` - Connects `PitchNetAudioProcessor` (both editor-open and headless ARA/non-ARA modes, routing headless ARA undo actions to `trackUndoManagers` and guarding unhydrated ARA archive shells) to `HttpControlBridge`.

## Thread Safety & Shutdown Guarantees
- **Audio thread (`processBlock` / `processBlockBypassed`):** Zero blocking I/O, zero IPC mutexes, zero JSON parsing. Playhead position and BPM are read lock-free via `PluginTransportController` atomics.
- **Message thread marshalling:** Every HTTP handler dispatches its work onto JUCE's message thread via `juce::MessageManager::callAsync` and waits on a shared `std::condition_variable` with a 5-second timeout.
- **Deadlock-free teardown:** `HttpControlBridge::stop()` runs at the top of `~PitchNetAudioProcessor()`, setting `stopping = true` and notifying the condition variable immediately before calling `server->stop()` and joining the listener thread. Any in-flight HTTP request unblocks immediately with `503 Service Unavailable`, preventing message-thread/worker-thread shutdown deadlocks, and the instance descriptor file is removed before the destructor exits.
