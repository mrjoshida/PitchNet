#pragma once

#include "IpcBridgeHost.h"
#include "IpcTypes.h"

#include <atomic>
#include <functional>
#include <memory>

namespace pitchnet::ipc
{

struct EngineResult
{
    int statusCode = 200;
    juce::var body;
};

struct EditContext
{
    double timelineOffsetSeconds = 0.0;
    bool isInteractiveDragActive = false;
    juce::String regionKey;
    std::shared_ptr<std::atomic<bool>> hostAlive;
    std::function<Project*()> resolveProject;
    std::function<void(Project&, bool noteListChanged, bool needsResynthesis)> onChanged;
};

class NoteEditEngine
{
public:
    static juce::var buildStateJson(const IpcBridgeHost& host, const Project* project);
    static juce::var buildNotesJson(const IpcBridgeHost& host, const Project* project);

    static EngineResult applyEditBatch(
        Project& project,
        PitchUndoManager* undoManager,
        const juce::var& requestJson,
        const EditContext& context);

    static EngineResult applyQuantize(
        Project& project,
        PitchUndoManager* undoManager,
        const juce::var& requestJson,
        const EditContext& context);
};

} // namespace pitchnet::ipc
