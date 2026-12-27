#include "NoteEditEngine.h"

#include "../Audio/BreathSibilanceDetector.h"
#include "../UI/PianoRoll/NoteSplitter.h"
#include "../Undo/DragActions.h"
#include "../Undo/GainEditAction.h"
#include "../Undo/NoteActions.h"
#include "../Undo/PitchToolAction.h"
#include "../Utils/Constants.h"
#include "../Utils/PitchCurveProcessor.h"
#include "../Utils/TransformParams.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <vector>

namespace pitchnet::ipc
{
namespace
{

double normalizeZero(double v)
{
    return std::abs(v) < 1.0e-9 ? 0.0 : v;
}

bool isNoteBreathOrSibilant(const Project& project, const Note& note)
{
    const auto& labels = project.getAudioData().breathSibilance;
    if (labels.empty())
        return false;

    const int start = std::max(0, note.getSrcStartFrame());
    const int end = std::min(note.getSrcEndFrame(), static_cast<int>(labels.size()));
    if (end <= start)
        return false;

    int noiseCount = 0;
    for (int f = start; f < end; ++f)
    {
        if (breathsibilance::isNoise(labels[static_cast<size_t>(f)]))
            ++noiseCount;
    }
    return noiseCount * 2 >= (end - start);
}

void rebuildAndMarkDirty(Project& project, int minFrame, int maxFrame)
{
    PitchCurveProcessor::rebuildBaseFromNotes(project);
    if (maxFrame >= minFrame)
        project.markNoteEditDirtyRange(minFrame, maxFrame);
    project.setModified(true);
}

void markAllNotesBounds(const Project& project, int& minFrame, int& maxFrame)
{
    for (const auto& n : project.getNotes())
    {
        if (n.isRest())
            continue;
        minFrame = std::min(minFrame, n.getStartFrame());
        maxFrame = std::max(maxFrame, n.getEndFrame());
    }
}

class CompositeUndoAction final : public UndoableAction
{
public:
    CompositeUndoAction(Project& projectIn,
                        std::vector<std::unique_ptr<UndoableAction>> actionsIn,
                        juce::String nameIn,
                        bool rebuildCurvesIn,
                        int minFrameIn,
                        int maxFrameIn,
                        std::function<void(bool)> onAfterApplyIn)
        : project(projectIn),
          actions(std::move(actionsIn)),
          name(std::move(nameIn)),
          rebuildCurves(rebuildCurvesIn),
          minFrame(minFrameIn),
          maxFrame(maxFrameIn),
          onAfterApply(std::move(onAfterApplyIn))
    {
    }

    void undo() override
    {
        for (auto it = actions.rbegin(); it != actions.rend(); ++it)
        {
            if (*it)
                (*it)->undo();
        }
        finalize();
    }

    void redo() override
    {
        for (auto& action : actions)
        {
            if (action)
                action->redo();
        }
        finalize();
    }

    juce::String getName() const override { return name; }

    bool requiresAudioResynthesis() const override
    {
        for (const auto& action : actions)
        {
            if (action && action->requiresAudioResynthesis())
                return true;
        }
        return false;
    }

private:
    void finalize()
    {
        if (rebuildCurves)
            rebuildAndMarkDirty(project, minFrame, maxFrame);
        else
            project.setModified(true);

        if (onAfterApply)
            onAfterApply(requiresAudioResynthesis());
    }

    Project& project;
    std::vector<std::unique_ptr<UndoableAction>> actions;
    juce::String name;
    bool rebuildCurves = false;
    int minFrame = std::numeric_limits<int>::max();
    int maxFrame = -1;
    std::function<void(bool)> onAfterApply;
};

bool parseIdArray(const juce::var& value, std::vector<juce::int64>& outIds, juce::String& error)
{
    const auto* arr = value.getArray();
    if (arr == nullptr)
    {
        error = "Expected 'ids' to be an array of integer note IDs.";
        return false;
    }
    outIds.clear();
    outIds.reserve(static_cast<size_t>(arr->size()));
    for (const auto& item : *arr)
    {
        if (!item.isInt() && !item.isInt64() && !item.isDouble())
        {
            error = "Every entry in 'ids' must be a numeric note ID.";
            return false;
        }
        outIds.push_back(static_cast<juce::int64>(item));
    }
    return true;
}

bool parseNumericValue(const juce::var& value, double& outNumber)
{
    if (!value.isDouble() && !value.isInt() && !value.isInt64())
        return false;
    const double v = static_cast<double>(value);
    if (!std::isfinite(v))
        return false;
    outNumber = v;
    return true;
}

float snapMidiToPitchClassMask(float midi, std::uint16_t mask)
{
    if (mask == 0 || mask == 0x0FFFu)
        return std::round(midi);

    const int roundedMidi = static_cast<int>(std::round(midi));
    constexpr int kSearchRadius = 24;
    constexpr float kTieEpsilon = 1.0e-4f;

    int bestMidi = roundedMidi;
    float bestDistance = std::numeric_limits<float>::max();
    int bestRoundedDistance = std::numeric_limits<int>::max();

    for (int candidate = roundedMidi - kSearchRadius; candidate <= roundedMidi + kSearchRadius; ++candidate)
    {
        const int pc = ((candidate % 12) + 12) % 12;
        if ((mask & static_cast<std::uint16_t>(1u << pc)) == 0)
            continue;

        const float distance = std::abs(static_cast<float>(candidate) - midi);
        const int roundedDistance = std::abs(candidate - roundedMidi);
        const bool isCloser = distance < bestDistance - kTieEpsilon;
        const bool isTie = std::abs(distance - bestDistance) <= kTieEpsilon;
        const bool betterRounded = roundedDistance < bestRoundedDistance;
        const bool lowerTie = roundedDistance == bestRoundedDistance && candidate < bestMidi;

        if (isCloser || (isTie && (betterRounded || lowerTie)))
        {
            bestDistance = distance;
            bestRoundedDistance = roundedDistance;
            bestMidi = candidate;
        }
    }
    return static_cast<float>(bestMidi);
}

void rollbackActions(std::vector<std::unique_ptr<UndoableAction>>& applied)
{
    for (auto it = applied.rbegin(); it != applied.rend(); ++it)
    {
        if (*it)
            (*it)->undo();
    }
    applied.clear();
}

} // namespace

juce::var NoteEditEngine::buildStateJson(const IpcBridgeHost& host, const Project* project)
{
    auto obj = std::make_unique<juce::DynamicObject>();
    obj->setProperty("track_name", host.getTrackName());

    int keyRoot = 0;
    ScaleMode scaleMode = ScaleMode::Chromatic;
    if (project != nullptr)
    {
        keyRoot = project->getScaleRootNote();
        scaleMode = project->getScaleMode();
        if (scaleMode == ScaleMode::None || scaleMode == ScaleMode::Chromatic)
        {
            const auto preferred = project->getPreferredScaleMode();
            if (preferred != ScaleMode::None)
                scaleMode = preferred;
        }
    }

    double bpm = host.getBpm();
    if ((bpm <= 0.0 || !std::isfinite(bpm)) && project != nullptr)
        bpm = project->getTimelineTempoBpm();
    if (bpm <= 0.0 || !std::isfinite(bpm))
        bpm = 120.0;

    obj->setProperty("key", keyRootToName(keyRoot));
    obj->setProperty("scale", scaleModeToString(scaleMode));
    obj->setProperty("bpm", bpm);
    obj->setProperty("playhead_sec", normalizeZero(host.getPlayheadSec()));
    obj->setProperty("region_count", host.getRegionCount());
    return juce::var(obj.release());
}

juce::var NoteEditEngine::buildNotesJson(const Project* project)
{
    juce::Array<juce::var> notesArray;
    if (project == nullptr)
        return juce::var(notesArray);

    const auto& audioData = project->getAudioData();
    const double timelineOffset = audioData.timelineOffsetSeconds;

    for (const auto& note : project->getNotes())
    {
        if (note.isRest())
            continue;

        const float adjustedMidi = note.getAdjustedMidiNote();
        const int nearestMidi = static_cast<int>(std::lround(adjustedMidi));
        const double centsOffset =
            std::round((static_cast<double>(adjustedMidi) - static_cast<double>(nearestMidi)) * 10000.0) / 100.0;

        auto obj = std::make_unique<juce::DynamicObject>();
        obj->setProperty("id", note.getId());
        obj->setProperty("start_sec",
                         normalizeZero(static_cast<double>(framesToSeconds(note.getStartFrame())) + timelineOffset));
        obj->setProperty("duration_sec",
                         normalizeZero(static_cast<double>(framesToSeconds(note.getDurationFrames()))));
        obj->setProperty("midi_note", nearestMidi);
        obj->setProperty("cents_offset", normalizeZero(centsOffset));
        obj->setProperty("pitch_drift", normalizeZero(static_cast<double>(note.getPitchDrift())));
        obj->setProperty("vibrato_depth", normalizeZero(static_cast<double>(note.getVibrato())));
        obj->setProperty("formant_semitones", normalizeZero(static_cast<double>(note.getFormantShift())));
        obj->setProperty("gain_db", normalizeZero(static_cast<double>(note.getVolumeDb())));
        obj->setProperty("is_breath_or_sibilant", isNoteBreathOrSibilant(*project, note));

        notesArray.add(juce::var(obj.release()));
    }

    return juce::var(notesArray);
}

EngineResult NoteEditEngine::applyEditBatch(
    Project& project,
    PitchUndoManager* undoManager,
    const juce::var& requestJson,
    std::function<void(bool needsResynthesis)> onChanged)
{
    auto* rootObj = requestJson.getDynamicObject();
    if (rootObj == nullptr)
        return {400, makeErrorJson("Request body must be a JSON object.")};

    const auto& opsVar = rootObj->getProperty("ops");
    const auto* opsArr = opsVar.getArray();
    if (opsArr == nullptr || opsArr->isEmpty())
        return {400, makeErrorJson("Field 'ops' must be a non-empty array.")};

    std::vector<std::unique_ptr<UndoableAction>> appliedActions;
    std::set<juce::int64> modifiedIds;
    bool anyRebuildNeeded = false;
    bool anyResynthNeeded = false;
    int minDirtyFrame = std::numeric_limits<int>::max();
    int maxDirtyFrame = -1;

    auto expandBounds = [&](const Note& n) {
        minDirtyFrame = std::min(minDirtyFrame, n.getStartFrame());
        maxDirtyFrame = std::max(maxDirtyFrame, n.getEndFrame());
    };

    for (int opIdx = 0; opIdx < opsArr->size(); ++opIdx)
    {
        const auto& opVar = opsArr->getReference(opIdx);
        auto* opObj = opVar.getDynamicObject();
        if (opObj == nullptr)
        {
            rollbackActions(appliedActions);
            return {400, makeErrorJson("Each entry in 'ops' must be an object.")};
        }

        const auto type = opObj->getProperty("type").toString();
        std::vector<juce::int64> ids;
        juce::String idError;
        if (!parseIdArray(opObj->getProperty("ids"), ids, idError) || ids.empty())
        {
            rollbackActions(appliedActions);
            return {400, makeErrorJson(idError.isNotEmpty() ? idError : "Operation 'ids' must be non-empty.")};
        }

        if (type == "move_pitch")
        {
            double deltaSt = 0.0;
            if (!parseNumericValue(opObj->getProperty("value"), deltaSt))
            {
                rollbackActions(appliedActions);
                return {400, makeErrorJson("move_pitch requires a finite numeric 'value' (semitones).")};
            }

            std::vector<Note*> notes;
            std::vector<float> oldMidis;
            std::vector<float> newMidis;
            notes.reserve(ids.size());
            oldMidis.reserve(ids.size());
            newMidis.reserve(ids.size());

            for (const auto id : ids)
            {
                auto* note = project.findNoteById(id);
                if (note == nullptr || note->isRest())
                {
                    rollbackActions(appliedActions);
                    return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
                }
                const float oldMidi = note->getMidiNote();
                const float newMidi = juce::jlimit(static_cast<float>(MIN_MIDI_NOTE),
                                                   static_cast<float>(MAX_MIDI_NOTE),
                                                   oldMidi + static_cast<float>(deltaSt));
                notes.push_back(note);
                oldMidis.push_back(oldMidi);
                newMidis.push_back(newMidi);
                expandBounds(*note);
                modifiedIds.insert(id);
            }

            auto action = std::make_unique<MultiNoteMidiNudgeAction>(
                project, notes, std::move(oldMidis), std::move(newMidis));
            action->redo();
            appliedActions.push_back(std::move(action));
            anyRebuildNeeded = true;
            anyResynthNeeded = true;
        }
        else if (type == "scale_drift" || type == "shift_formant")
        {
            double val = 0.0;
            if (!parseNumericValue(opObj->getProperty("value"), val))
            {
                rollbackActions(appliedActions);
                return {400, makeErrorJson(type + " requires a finite numeric 'value'.")};
            }

            std::vector<Note*> notes;
            std::vector<TransformParams> oldParams;
            std::vector<TransformParams> newParams;
            notes.reserve(ids.size());
            oldParams.reserve(ids.size());
            newParams.reserve(ids.size());

            for (const auto id : ids)
            {
                auto* note = project.findNoteById(id);
                if (note == nullptr || note->isRest())
                {
                    rollbackActions(appliedActions);
                    return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
                }
                const auto before = TransformParams::fromNote(*note);
                auto after = before;
                if (type == "scale_drift")
                    after.pitchDrift = juce::jlimit(-10.0f, 10.0f, static_cast<float>(val));
                else
                    after.formantShift = juce::jlimit(-12.0f, 12.0f, static_cast<float>(val));

                notes.push_back(note);
                oldParams.push_back(before);
                newParams.push_back(after);
                expandBounds(*note);
                modifiedIds.insert(id);
            }

            auto action = std::make_unique<PitchToolAction>(
                &project, notes, std::move(oldParams), std::move(newParams));
            action->redo();
            appliedActions.push_back(std::move(action));
            anyRebuildNeeded = true;
            anyResynthNeeded = true;
        }
        else if (type == "set_gain")
        {
            double gainDb = 0.0;
            if (!parseNumericValue(opObj->getProperty("value"), gainDb))
            {
                rollbackActions(appliedActions);
                return {400, makeErrorJson("set_gain requires a finite numeric 'value' (dB).")};
            }
            const float clampedDb = juce::jlimit(-60.0f, 24.0f, static_cast<float>(gainDb));

            std::vector<Note*> notes;
            std::vector<float> oldVols;
            std::vector<float> newVols;
            std::vector<float> balances;
            notes.reserve(ids.size());

            for (const auto id : ids)
            {
                auto* note = project.findNoteById(id);
                if (note == nullptr || note->isRest())
                {
                    rollbackActions(appliedActions);
                    return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
                }
                notes.push_back(note);
                oldVols.push_back(note->getVolumeDb());
                newVols.push_back(clampedDb);
                balances.push_back(note->getSibilantBalance());
                modifiedIds.insert(id);
            }

            auto action = gainedit::noteGains(
                project, notes, std::move(oldVols), std::move(newVols),
                balances, balances, nullptr, "IPC Set Gain");
            action->redo();
            appliedActions.push_back(std::move(action));
        }
        else if (type == "split_at")
        {
            if (ids.size() != 1)
            {
                rollbackActions(appliedActions);
                return {400, makeErrorJson("split_at requires exactly one note ID in 'ids'.")};
            }
            double splitSec = 0.0;
            if (!parseNumericValue(opObj->getProperty("value"), splitSec))
            {
                rollbackActions(appliedActions);
                return {400, makeErrorJson("split_at requires a finite numeric 'value' (seconds).")};
            }

            auto* note = project.findNoteById(ids[0]);
            if (note == nullptr || note->isRest())
            {
                rollbackActions(appliedActions);
                return {400, makeErrorJson("Note ID not found: " + juce::String(ids[0]))};
            }

            const double relativeSec = splitSec - project.getAudioData().timelineOffsetSeconds;
            const int splitFrame = secondsToFrames(static_cast<float>(relativeSec));
            expandBounds(*note);

            PitchUndoManager collector;
            collector.decorateAction = [&](std::unique_ptr<UndoableAction> act) -> std::unique_ptr<UndoableAction> {
                if (act)
                    appliedActions.push_back(std::move(act));
                return nullptr;
            };

            NoteSplitter splitter;
            splitter.setProject(&project);
            splitter.setUndoManager(&collector);
            if (!splitter.splitNoteAtFrame(note, splitFrame))
            {
                rollbackActions(appliedActions);
                return {400, makeErrorJson("Cannot split note " + juce::String(ids[0]) +
                                           " at " + juce::String(splitSec, 4) + "s (out of note bounds).")};
            }

            modifiedIds.insert(ids[0]);
            anyRebuildNeeded = true;
        }
        else if (type == "merge_ids")
        {
            if (ids.size() < 2)
            {
                rollbackActions(appliedActions);
                return {400, makeErrorJson("merge_ids requires at least two note IDs in 'ids'.")};
            }

            std::vector<std::pair<int, juce::int64>> ordered;
            ordered.reserve(ids.size());
            std::set<juce::int64> seen;
            for (const auto id : ids)
            {
                if (!seen.insert(id).second)
                    continue;
                auto* note = project.findNoteById(id);
                if (note == nullptr || note->isRest())
                {
                    rollbackActions(appliedActions);
                    return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
                }
                ordered.emplace_back(note->getStartFrame(), id);
                expandBounds(*note);
            }
            if (ordered.size() < 2)
            {
                rollbackActions(appliedActions);
                return {400, makeErrorJson("merge_ids requires at least two distinct note IDs.")};
            }
            std::sort(ordered.begin(), ordered.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            PitchUndoManager collector;
            collector.decorateAction = [&](std::unique_ptr<UndoableAction> act) -> std::unique_ptr<UndoableAction> {
                if (act)
                    appliedActions.push_back(std::move(act));
                return nullptr;
            };

            NoteSplitter splitter;
            splitter.setProject(&project);
            splitter.setUndoManager(&collector);

            const juce::int64 anchorId = ordered[0].second;
            for (size_t i = 1; i < ordered.size(); ++i)
            {
                auto* first = project.findNoteById(anchorId);
                auto* second = project.findNoteById(ordered[i].second);
                if (first == nullptr || second == nullptr || !splitter.mergeNotes(first, second))
                {
                    rollbackActions(appliedActions);
                    return {400, makeErrorJson("Notes are not adjacent/mergeable for merge_ids.")};
                }
                modifiedIds.insert(anchorId);
                modifiedIds.insert(ordered[i].second);
            }
            anyRebuildNeeded = true;
        }
        else
        {
            rollbackActions(appliedActions);
            return {400, makeErrorJson("Unsupported edit op type: " + type)};
        }
    }

    if (anyRebuildNeeded)
        rebuildAndMarkDirty(project, minDirtyFrame, maxDirtyFrame);
    else
        project.setModified(true);

    const juce::String undoName = opsArr->size() == 1
        ? ("IPC " + opsArr->getReference(0).getProperty("type", "edit").toString())
        : "IPC Edit Batch";

    if (undoManager != nullptr && !appliedActions.empty())
    {
        auto composite = std::make_unique<CompositeUndoAction>(
            project,
            std::move(appliedActions),
            undoName,
            anyRebuildNeeded,
            minDirtyFrame,
            maxDirtyFrame,
            onChanged);
        undoManager->addAction(std::move(composite));
    }

    if (onChanged)
        onChanged(anyResynthNeeded);

    auto res = std::make_unique<juce::DynamicObject>();
    res->setProperty("ok", true);
    res->setProperty("applied_ops", opsArr->size());
    res->setProperty("notes_modified", static_cast<int>(modifiedIds.size()));
    res->setProperty("undo_name", undoName);
    return {200, juce::var(res.release())};
}

EngineResult NoteEditEngine::applyQuantize(
    Project& project,
    PitchUndoManager* undoManager,
    const juce::var& requestJson,
    std::function<void(bool needsResynthesis)> onChanged)
{
    auto* rootObj = requestJson.getDynamicObject();
    if (rootObj == nullptr)
        return {400, makeErrorJson("Request body must be a JSON object.")};

    std::vector<Note*> targetNotes;
    const auto& noteIdsVar = rootObj->getProperty("note_ids");
    if (!noteIdsVar.isVoid() && !noteIdsVar.isUndefined())
    {
        std::vector<juce::int64> ids;
        juce::String idErr;
        if (!parseIdArray(noteIdsVar, ids, idErr))
            return {400, makeErrorJson(idErr)};

        if (!ids.empty())
        {
            for (const auto id : ids)
            {
                auto* note = project.findNoteById(id);
                if (note == nullptr || note->isRest())
                    return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
                targetNotes.push_back(note);
            }
        }
    }

    if (targetNotes.empty())
    {
        for (auto& note : project.getNotes())
        {
            if (!note.isRest())
                targetNotes.push_back(&note);
        }
    }

    std::uint16_t scaleMask = 0x0FFFu;
    const auto& scalePcsVar = rootObj->getProperty("scale_pcs");
    if (!scalePcsVar.isVoid() && !scalePcsVar.isUndefined())
    {
        const auto* pcsArr = scalePcsVar.getArray();
        if (pcsArr == nullptr)
            return {400, makeErrorJson("Field 'scale_pcs' must be an array of pitch classes (0-11).")};

        if (!pcsArr->isEmpty())
        {
            scaleMask = 0;
            for (const auto& pcVar : *pcsArr)
            {
                if (!pcVar.isInt() && !pcVar.isInt64() && !pcVar.isDouble())
                    return {400, makeErrorJson("Every entry in 'scale_pcs' must be an integer 0-11.")};
                const int pc = static_cast<int>(pcVar);
                if (pc < 0 || pc > 11)
                    return {400, makeErrorJson("Pitch class out of range (expected 0-11): " + juce::String(pc))};
                scaleMask |= static_cast<std::uint16_t>(1u << pc);
            }
        }
    }

    double centerPct = 100.0;
    const bool hasCenter = rootObj->hasProperty("center_pct");
    if (hasCenter && !parseNumericValue(rootObj->getProperty("center_pct"), centerPct))
        return {400, makeErrorJson("Field 'center_pct' must be a finite number (0-100).")};
    centerPct = juce::jlimit(0.0, 100.0, centerPct);

    double driftPct = 0.0;
    const bool hasDrift = rootObj->hasProperty("drift_pct");
    if (hasDrift && !parseNumericValue(rootObj->getProperty("drift_pct"), driftPct))
        return {400, makeErrorJson("Field 'drift_pct' must be a finite number (0-100).")};
    driftPct = juce::jlimit(0.0, 100.0, driftPct);

    std::vector<float> oldMidis;
    std::vector<float> newMidis;
    std::vector<float> oldDrifts;
    std::vector<float> newDrifts;
    oldMidis.reserve(targetNotes.size());
    newMidis.reserve(targetNotes.size());
    oldDrifts.reserve(targetNotes.size());
    newDrifts.reserve(targetNotes.size());

    const float centerStrength = static_cast<float>(centerPct);
    const float targetDrift = 1.0f - static_cast<float>(driftPct) / 100.0f;

    for (auto* note : targetNotes)
    {
        const float currentMidi = note->getMidiNote();
        const float sourceMidi = note->getLastNonMacroMidiNote();
        const float snapped = snapMidiToPitchClassMask(sourceMidi, scaleMask);
        const float correctedMidi = juce::jlimit(
            static_cast<float>(MIN_MIDI_NOTE),
            static_cast<float>(MAX_MIDI_NOTE),
            snapped + (sourceMidi - snapped) * ((100.0f - centerStrength) / 100.0f));

        oldMidis.push_back(currentMidi);
        newMidis.push_back(hasCenter ? correctedMidi : currentMidi);
        oldDrifts.push_back(note->getPitchDrift());
        newDrifts.push_back(hasDrift ? targetDrift : note->getPitchDrift());
    }

    const float oldProjectCenter = project.getPitchCenter();
    const float newProjectCenter = hasCenter ? centerStrength : oldProjectCenter;

    auto applyCallback = [&project, onChanged](float pitchCenterVal,
                                               const std::vector<Note*>& notes) {
        project.setPitchCenter(pitchCenterVal);
        int minFrame = std::numeric_limits<int>::max();
        int maxFrame = -1;
        for (const auto* note : notes)
        {
            if (note != nullptr)
            {
                minFrame = std::min(minFrame, note->getStartFrame());
                maxFrame = std::max(maxFrame, note->getEndFrame());
            }
        }
        if (maxFrame < minFrame)
            markAllNotesBounds(project, minFrame, maxFrame);
        rebuildAndMarkDirty(project, minFrame, maxFrame);
        if (onChanged)
            onChanged(true);
    };

    if (!targetNotes.empty())
    {
        auto action = std::make_unique<PitchCenterCorrectionAction>(
            project,
            targetNotes,
            std::move(oldMidis),
            std::move(newMidis),
            std::move(oldDrifts),
            std::move(newDrifts),
            oldProjectCenter,
            newProjectCenter,
            applyCallback);
        action->redo();
        for (auto* note : targetNotes)
        {
            if (hasCenter)
                note->setMacroPitchCenter(centerStrength);
        }
        if (undoManager != nullptr)
            undoManager->addAction(std::move(action));
    }

    auto res = std::make_unique<juce::DynamicObject>();
    res->setProperty("ok", true);
    res->setProperty("notes_modified", static_cast<int>(targetNotes.size()));
    res->setProperty("center_pct", centerPct);
    res->setProperty("drift_pct", driftPct);
    return {200, juce::var(res.release())};
}

} // namespace pitchnet::ipc
