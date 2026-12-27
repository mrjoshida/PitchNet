#pragma once

#include "IpcBridgeHost.h"
#include "IpcTypes.h"
#include <functional>

namespace pitchnet::ipc
{

struct EngineResult
{
    int statusCode = 200;
    juce::var body;
};

class NoteEditEngine
{
public:
    static juce::var buildStateJson(const IpcBridgeHost& host, const Project* project);
    static juce::var buildNotesJson(const Project* project);

    static EngineResult applyEditBatch(
        Project& project,
        PitchUndoManager* undoManager,
        const juce::var& requestJson,
        std::function<void(bool needsResynthesis)> onChanged);

    static EngineResult applyQuantize(
        Project& project,
        PitchUndoManager* undoManager,
        const juce::var& requestJson,
        std::function<void(bool needsResynthesis)> onChanged);
};

} // namespace pitchnet::ipc
