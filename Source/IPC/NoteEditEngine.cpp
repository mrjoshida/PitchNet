#include "NoteEditEngine.h"

#include "../Audio/BreathSibilanceDetector.h"
#include "../Audio/ProjectGain.h"
#include "../Models/SharedNoteSummaryBus.h"
#include "../UI/PianoRoll/NoteSplitter.h"
#include "../Undo/GainEditAction.h"
#include "../Undo/NoteActions.h"
#include "../Utils/Constants.h"
#include "../Utils/PitchCurveProcessor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

namespace pitchnet::ipc
{
namespace
{

double normalizeZero(double v)
{
    if (!std::isfinite(v) || std::abs(v) < 1.0e-9)
        return 0.0;
    return v;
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

void restoreDirtyRange(Project& project, const std::pair<int, int>& savedRange)
{
    project.clearF0DirtyRange();
    if (savedRange.first >= 0 && savedRange.second >= 0)
        project.setF0DirtyRange(savedRange.first, savedRange.second);
}

bool noteCurvesDiffer(const Note& a, const Note& b)
{
    return a.getDeltaPitch() != b.getDeltaPitch() ||
           a.getOriginalDeltaPitch() != b.getOriginalDeltaPitch() ||
           a.getBakedDeltaPitch() != b.getBakedDeltaPitch() ||
           a.getMidiNote() != b.getMidiNote() ||
           a.getPitchOffset() != b.getPitchOffset() ||
           a.getTiltLeft() != b.getTiltLeft() ||
           a.getTiltRight() != b.getTiltRight();
}

struct MovePitchEntry
{
    juce::int64 id = 0;
    float oldMidi = 0.0f;
    float newMidi = 0.0f;
    float oldLastNonMacro = 0.0f;
    float newLastNonMacro = 0.0f;
    float oldMacroCenter = 0.0f;
    float newMacroCenter = 0.0f;
};

struct FloatEntry
{
    juce::int64 id = 0;
    float oldVal = 0.0f;
    float newVal = 0.0f;
};

struct StepRecord
{
    enum class Kind
    {
        MovePitch,
        Drift,
        Formant,
        Gain,
        Split,
        Merge
    };

    Kind kind = Kind::MovePitch;
    std::vector<MovePitchEntry> moveEntries;
    std::vector<FloatEntry> floatEntries;
    int gainFirstSample = 0;
    int gainLastSample = 0;
    Note originalNote;
    Note firstNote;
    Note secondNote;
    Note mergedNote;
    std::vector<Note> neighboursBefore;
    std::vector<Note> neighboursAfter;
};

class IpcEditUndoAction final : public UndoableAction
{
public:
    IpcEditUndoAction(std::shared_ptr<std::atomic<bool>> hostAliveIn,
                      std::function<Project*()> resolveProjectIn,
                      std::function<void(Project&, bool, bool)> onChangedIn,
                      std::vector<StepRecord> stepsIn,
                      juce::String nameIn,
                      juce::String regionKeyIn)
        : hostAlive(std::move(hostAliveIn)),
          resolveProject(std::move(resolveProjectIn)),
          onChanged(std::move(onChangedIn)),
          steps(std::move(stepsIn)),
          name(std::move(nameIn)),
          regionKey(std::move(regionKeyIn))
    {
    }

    void undo() override { apply(false); }
    void redo() override { apply(true); }

    juce::String getName() const override { return name; }
    bool ownsProjectContext() const override { return true; }
    bool belongsToContext(const juce::String& key) const override
    {
        return regionKey.isNotEmpty() && regionKey == key;
    }

    // Return false because our own callback handles resynthesis and UI refresh.
    // Returning true causes MainComponent::afterHistoryChange() to fire a second
    // redundant vocoder pass on Cmd+Z / Cmd+Shift+Z.
    bool requiresAudioResynthesis() const override { return false; }

private:
    void apply(bool isRedo)
    {
        if (hostAlive && !hostAlive->load())
            return;
        auto* project = resolveProject ? resolveProject() : nullptr;
        if (project == nullptr)
            return;

        bool rebuildCurves = false;
        bool noteListChanged = false;
        bool needsResynth = false;
        bool anyApplied = false;
        int minFrame = std::numeric_limits<int>::max();
        int maxFrame = -1;

        auto expandNote = [&](const Note& n) {
            minFrame = std::min(minFrame, n.getStartFrame());
            maxFrame = std::max(maxFrame, n.getEndFrame());
        };

        auto applyOne = [&](const StepRecord& step) {
            switch (step.kind)
            {
                case StepRecord::Kind::MovePitch:
                {
                    bool matched = false;
                    for (const auto& entry : step.moveEntries)
                    {
                        if (auto* note = project->findNoteById(entry.id))
                        {
                            note->setMidiNote(isRedo ? entry.newMidi : entry.oldMidi);
                            note->setLastNonMacroMidiNote(isRedo ? entry.newLastNonMacro : entry.oldLastNonMacro);
                            note->setMacroPitchCenter(isRedo ? entry.newMacroCenter : entry.oldMacroCenter);
                            note->markDirty();
                            note->markSynthDirty();
                            expandNote(*note);
                            matched = true;
                            anyApplied = true;
                        }
                    }
                    if (matched)
                    {
                        rebuildCurves = true;
                        needsResynth = true;
                    }
                    break;
                }
                case StepRecord::Kind::Drift:
                {
                    bool matched = false;
                    for (const auto& entry : step.floatEntries)
                    {
                        if (auto* note = project->findNoteById(entry.id))
                        {
                            note->setPitchDrift(isRedo ? entry.newVal : entry.oldVal);
                            note->markDirty();
                            note->markSynthDirty();
                            expandNote(*note);
                            matched = true;
                            anyApplied = true;
                        }
                    }
                    if (matched)
                    {
                        rebuildCurves = true;
                        needsResynth = true;
                    }
                    break;
                }
                case StepRecord::Kind::Formant:
                {
                    bool matched = false;
                    for (const auto& entry : step.floatEntries)
                    {
                        if (auto* note = project->findNoteById(entry.id))
                        {
                            note->setFormantShift(isRedo ? entry.newVal : entry.oldVal);
                            note->markDirty();
                            note->markSynthDirty();
                            expandNote(*note);
                            matched = true;
                            anyApplied = true;
                        }
                    }
                    if (matched)
                    {
                        rebuildCurves = true;
                        needsResynth = true;
                    }
                    break;
                }
                case StepRecord::Kind::Gain:
                {
                    bool matched = false;
                    for (const auto& entry : step.floatEntries)
                    {
                        if (project->findNoteById(entry.id) != nullptr)
                        {
                            matched = true;
                            break;
                        }
                    }
                    if (!matched)
                        break;
                    auto setVols = [&](bool targetAfter) {
                        for (const auto& entry : step.floatEntries)
                        {
                            if (auto* note = project->findNoteById(entry.id))
                            {
                                note->setVolumeDb(targetAfter ? entry.newVal : entry.oldVal);
                                note->setRenderedEdit(!note->isNeutralForOriginalWaveform());
                            }
                        }
                    };
                    setVols(!isRedo);
                    GainEditAction::applyChange(
                        *project,
                        [&]() { setVols(isRedo); },
                        step.gainFirstSample,
                        step.gainLastSample);
                    anyApplied = true;
                    break;
                }
                case StepRecord::Kind::Split:
                {
                    if (isRedo)
                    {
                        if (project->findNoteById(step.firstNote.getId()) == nullptr)
                            break;
                        restoreNotes(*project, {step.firstNote});
                        project->addNote(step.secondNote);
                        restoreNotes(*project, step.neighboursAfter);
                        expandNote(step.firstNote);
                        expandNote(step.secondNote);
                    }
                    else
                    {
                        if (project->findNoteById(step.originalNote.getId()) == nullptr)
                            break;
                        project->removeNoteById(step.secondNote.getId());
                        restoreNotes(*project, {step.originalNote});
                        restoreNotes(*project, step.neighboursBefore);
                        expandNote(step.originalNote);
                    }
                    rebuildCurves = true;
                    noteListChanged = true;
                    anyApplied = true;
                    break;
                }
                case StepRecord::Kind::Merge:
                {
                    if (isRedo)
                    {
                        if (project->findNoteById(step.mergedNote.getId()) == nullptr)
                            break;
                        restoreNotes(*project, {step.mergedNote});
                        project->removeNoteById(step.secondNote.getId());
                        restoreNotes(*project, step.neighboursAfter);
                        expandNote(step.mergedNote);
                    }
                    else
                    {
                        if (project->findNoteById(step.firstNote.getId()) == nullptr)
                            break;
                        restoreNotes(*project, {step.firstNote});
                        project->addNote(step.secondNote);
                        restoreNotes(*project, step.neighboursBefore);
                        expandNote(step.firstNote);
                        expandNote(step.secondNote);
                    }
                    rebuildCurves = true;
                    noteListChanged = true;
                    anyApplied = true;
                    break;
                }
            }
        };

        if (isRedo)
        {
            for (auto it = steps.begin(); it != steps.end(); ++it)
                applyOne(*it);
        }
        else
        {
            for (auto it = steps.rbegin(); it != steps.rend(); ++it)
                applyOne(*it);
        }

        if (!anyApplied)
            return;

        if (rebuildCurves)
            rebuildAndMarkDirty(*project, minFrame, maxFrame);
        else
            project->setModified(true);

        if (onChanged)
            onChanged(*project, noteListChanged, needsResynth);
    }

    std::shared_ptr<std::atomic<bool>> hostAlive;
    std::function<Project*()> resolveProject;
    std::function<void(Project&, bool, bool)> onChanged;
    std::vector<StepRecord> steps;
    juce::String name;
    juce::String regionKey;
};

struct QuantizeEntry
{
    juce::int64 id = 0;
    float oldMidi = 0.0f;
    float newMidi = 0.0f;
    float oldLastNonMacro = 0.0f;
    float oldPitchOffset = 0.0f;
    float newPitchOffset = 0.0f;
    float oldMacroCenter = 0.0f;
    float newMacroCenter = 0.0f;
    float oldDrift = 1.0f;
    float newDrift = 1.0f;
};

class IpcQuantizeUndoAction final : public UndoableAction
{
public:
    IpcQuantizeUndoAction(std::shared_ptr<std::atomic<bool>> hostAliveIn,
                          std::function<Project*()> resolveProjectIn,
                          std::function<void(Project&, bool, bool)> onChangedIn,
                          std::vector<QuantizeEntry> entriesIn,
                          float oldProjectCenterIn,
                          float newProjectCenterIn,
                          bool applyCenterIn,
                          bool applyProjectCenterIn,
                          bool applyDriftIn,
                          juce::String regionKeyIn)
        : hostAlive(std::move(hostAliveIn)),
          resolveProject(std::move(resolveProjectIn)),
          onChanged(std::move(onChangedIn)),
          entries(std::move(entriesIn)),
          oldProjectCenter(oldProjectCenterIn),
          newProjectCenter(newProjectCenterIn),
          applyCenter(applyCenterIn),
          applyProjectCenter(applyProjectCenterIn),
          applyDrift(applyDriftIn),
          regionKey(std::move(regionKeyIn))
    {
    }

    void undo() override { apply(false, true); }
    void redo() override { apply(true, true); }
    bool applyInitial() { return apply(true, false); }

    juce::String getName() const override { return "IPC Quantize"; }
    bool ownsProjectContext() const override { return true; }
    bool belongsToContext(const juce::String& key) const override
    {
        return regionKey.isNotEmpty() && regionKey == key;
    }
    bool requiresAudioResynthesis() const override { return false; }

private:
    bool apply(bool isRedo, bool shouldNotify)
    {
        if (hostAlive && !hostAlive->load())
            return false;
        auto* project = resolveProject ? resolveProject() : nullptr;
        if (project == nullptr)
            return false;

        int minFrame = std::numeric_limits<int>::max();
        int maxFrame = -1;
        bool anyMatched = false;

        for (const auto& entry : entries)
        {
            auto* note = project->findNoteById(entry.id);
            if (note == nullptr)
                continue;

            if (applyCenter)
            {
                note->setMidiNoteFromPitchCorrection(isRedo ? entry.newMidi : entry.oldMidi);
                note->setLastNonMacroMidiNote(entry.oldLastNonMacro);
                note->setPitchOffset(isRedo ? entry.newPitchOffset : entry.oldPitchOffset);
                note->setMacroPitchCenter(isRedo ? entry.newMacroCenter : entry.oldMacroCenter);
            }
            if (applyDrift)
                note->setPitchDrift(isRedo ? entry.newDrift : entry.oldDrift);

            note->markDirty();
            note->markSynthDirty();
            minFrame = std::min(minFrame, note->getStartFrame());
            maxFrame = std::max(maxFrame, note->getEndFrame());
            anyMatched = true;
        }

        if (!anyMatched)
        {
            if (applyProjectCenter)
                project->setPitchCenter(isRedo ? newProjectCenter : oldProjectCenter);
            return false;
        }

        if (applyProjectCenter)
            project->setPitchCenter(isRedo ? newProjectCenter : oldProjectCenter);

        if (maxFrame < minFrame)
            markAllNotesBounds(*project, minFrame, maxFrame);

        rebuildAndMarkDirty(*project, minFrame, maxFrame);
        if (shouldNotify && onChanged)
            onChanged(*project, false, true);
        return true;
    }

    std::shared_ptr<std::atomic<bool>> hostAlive;
    std::function<Project*()> resolveProject;
    std::function<void(Project&, bool, bool)> onChanged;
    std::vector<QuantizeEntry> entries;
    float oldProjectCenter = 0.0f;
    float newProjectCenter = 0.0f;
    bool applyCenter = false;
    bool applyProjectCenter = false;
    bool applyDrift = false;
    juce::String regionKey;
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
        juce::int64 id = 0;
        if (!parseStrictInt64(item, id))
        {
            error = "Every entry in 'ids' must be an exact integer note ID.";
            return false;
        }
        outIds.push_back(id);
    }
    return true;
}

bool parseNumericValue(const juce::var& value, double& outNumber)
{
    if (value.isBool() || (!value.isDouble() && !value.isInt() && !value.isInt64()))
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

void collectNeighbourDiffs(const std::vector<Note>& before,
                           const std::vector<Note>& after,
                           const std::set<juce::int64>& excludedIds,
                           std::vector<Note>& outBefore,
                           std::vector<Note>& outAfter)
{
    std::unordered_map<juce::int64, const Note*> beforeMap;
    beforeMap.reserve(before.size());
    for (const auto& n : before)
        beforeMap[n.getId()] = &n;

    for (const auto& afterNote : after)
    {
        if (excludedIds.count(afterNote.getId()) > 0)
            continue;
        auto it = beforeMap.find(afterNote.getId());
        if (it == beforeMap.end())
            continue;
        if (noteCurvesDiffer(*it->second, afterNote))
        {
            outBefore.push_back(*it->second);
            outAfter.push_back(afterNote);
        }
    }
}

struct BatchSnapshot
{
    std::vector<Note> notes;
    std::vector<float> f0;
    std::vector<float> baseF0;
    std::vector<float> basePitch;
    std::vector<float> deltaPitch;
    std::pair<int, int> dirtyRange{-1, -1};
    bool modified = false;
    bool hasWaveform = false;
    juce::AudioBuffer<float> waveform;

    static BatchSnapshot capture(const Project& project, bool includeWaveform)
    {
        BatchSnapshot snap;
        snap.notes = project.getNotes();
        const auto& audio = project.getAudioData();
        snap.f0 = audio.f0;
        snap.baseF0 = audio.baseF0;
        snap.basePitch = audio.basePitch;
        snap.deltaPitch = audio.deltaPitch;
        snap.dirtyRange = project.getF0DirtyRange();
        snap.modified = project.isModified();
        if (includeWaveform)
        {
            snap.hasWaveform = true;
            snap.waveform.makeCopyOf(audio.waveform);
        }
        return snap;
    }

    void restore(Project& project) const
    {
        project.getNotes() = notes;
        auto& audio = project.getAudioData();
        audio.f0 = f0;
        audio.baseF0 = baseF0;
        audio.basePitch = basePitch;
        audio.deltaPitch = deltaPitch;
        if (hasWaveform)
            audio.waveform.makeCopyOf(waveform);
        restoreDirtyRange(project, dirtyRange);
        project.setModified(modified);
    }
};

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
        const auto preferred = project->getPreferredScaleMode();
        if (preferred != ScaleMode::None && preferred != ScaleMode::Chromatic)
            scaleMode = preferred;
        else if (project->getDetectedScaleMode() != ScaleMode::None)
            scaleMode = project->getDetectedScaleMode();
        else
            scaleMode = project->getScaleMode();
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
    obj->setProperty("role", host.getInstanceRole());
    obj->setProperty("ara_bound", host.isAraBound());
    juce::Array<juce::var> rolesArray;
    for (const auto& r : host.getAraRoles())
        rolesArray.add(r);
    obj->setProperty("ara_roles", juce::var(rolesArray));
    obj->setProperty("has_editor", host.hasEditorOpen());
    obj->setProperty("has_project", project != nullptr && host.isActiveProjectHydratedForEditing());
    obj->setProperty("note_count", countNonRestNotes(project));

    juce::Array<juce::var> refTracksArray;
    const auto siblings =
        pitchnet::ghost::SharedNoteSummaryBus::getInstance().getSiblingSnapshots(
            host.getInstanceUuid());
    for (const auto& snap : siblings)
    {
        if (!snap || snap->isStub)
            continue;
        auto refObj = std::make_unique<juce::DynamicObject>();
        refObj->setProperty("uuid", snap->instanceId);
        refObj->setProperty("track_name", snap->trackName);
        refObj->setProperty("note_count", static_cast<int>(snap->notes.size()));
        refObj->setProperty("revision", static_cast<juce::int64>(snap->revision));
        refTracksArray.add(juce::var(refObj.release()));
    }
    obj->setProperty("reference_tracks", juce::var(refTracksArray));

    juce::Array<juce::var> captureRegionsArray;
    for (const auto& region : host.getCaptureRegions())
    {
        auto regObj = std::make_unique<juce::DynamicObject>();
        regObj->setProperty("start_sample", region.startSample);
        regObj->setProperty("end_sample", region.endSample);
        regObj->setProperty("start_sec", normalizeZero(region.startSec));
        regObj->setProperty("end_sec", normalizeZero(region.endSec));
        regObj->setProperty("sample_rate", region.sampleRate);
        regObj->setProperty("dirty", region.dirty);
        regObj->setProperty("has_processed", region.hasProcessed);
        captureRegionsArray.add(juce::var(regObj.release()));
    }
    obj->setProperty("capture_regions", juce::var(captureRegionsArray));
    return juce::var(obj.release());
}

juce::var NoteEditEngine::buildNotesJson(const IpcBridgeHost& host, const Project* project)
{
    juce::Array<juce::var> notesArray;
    if (project == nullptr)
        return juce::var(notesArray);

    const double timelineOffset = host.getTimelineOffsetSeconds();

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
    const EditContext& context)
{
    auto* rootObj = requestJson.getDynamicObject();
    if (rootObj == nullptr)
        return {400, makeErrorJson("Request body must be a JSON object.")};

    const auto& opsVar = rootObj->getProperty("ops");
    const auto* opsArr = opsVar.getArray();
    if (opsArr == nullptr || opsArr->isEmpty())
        return {400, makeErrorJson("Field 'ops' must be a non-empty array.")};

    if (context.isInteractiveDragActive)
        return {409, makeErrorJson("Cannot edit notes while an interactive UI drag or modal preview is active.")};

    bool hasGainOp = false;
    for (int i = 0; i < opsArr->size(); ++i)
    {
        if (auto* opObj = opsArr->getReference(i).getDynamicObject())
        {
            const auto t = opObj->getProperty("type").toString();
            if (t == "set_gain")
                hasGainOp = true;
        }
    }

    const BatchSnapshot snapshot = BatchSnapshot::capture(project, hasGainOp);
    auto rollback = [&]() {
        snapshot.restore(project);
    };

    std::vector<StepRecord> steps;
    steps.reserve(static_cast<size_t>(opsArr->size()));
    std::set<juce::int64> modifiedIds;
    bool anyRebuildNeeded = false;
    bool curvesDirtyInBatch = false;
    bool anyNoteListChanged = false;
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
            rollback();
            return {400, makeErrorJson("Each entry in 'ops' must be an object.")};
        }

        const auto type = opObj->getProperty("type").toString();
        std::vector<juce::int64> ids;
        juce::String idError;
        if (!parseIdArray(opObj->getProperty("ids"), ids, idError) || ids.empty())
        {
            rollback();
            return {400, makeErrorJson(idError.isNotEmpty() ? idError : "Operation 'ids' must be non-empty.")};
        }

        if (type == "move_pitch")
        {
            double deltaSt = 0.0;
            if (!parseNumericValue(opObj->getProperty("value"), deltaSt) ||
                std::abs(deltaSt) > 120.0)
            {
                rollback();
                return {400, makeErrorJson("move_pitch requires a finite numeric 'value' in [-120, 120] semitones.")};
            }

            StepRecord step;
            step.kind = StepRecord::Kind::MovePitch;
            std::set<juce::int64> seen;

            for (const auto id : ids)
            {
                if (!seen.insert(id).second)
                    continue;
                auto* note = project.findNoteById(id);
                if (note == nullptr || note->isRest())
                {
                    rollback();
                    return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
                }

                const float oldMidi = note->getMidiNote();
                const float oldLastNonMacro = note->getLastNonMacroMidiNote();
                const float oldMacroCenter = note->getMacroPitchCenter();
                const float offset = note->getPitchOffset();
                const float targetAdjusted = juce::jlimit(
                    static_cast<float>(MIN_MIDI_NOTE),
                    static_cast<float>(MAX_MIDI_NOTE),
                    oldMidi + offset + static_cast<float>(deltaSt));
                const float newMidi = targetAdjusted - offset;

                note->setMidiNote(newMidi);
                note->markDirty();
                note->markSynthDirty();

                step.moveEntries.push_back({
                    id,
                    oldMidi,
                    note->getMidiNote(),
                    oldLastNonMacro,
                    note->getLastNonMacroMidiNote(),
                    oldMacroCenter,
                    note->getMacroPitchCenter()
                });
                expandBounds(*note);
                modifiedIds.insert(id);
            }

            steps.push_back(std::move(step));
            anyRebuildNeeded = true;
            curvesDirtyInBatch = true;
            anyResynthNeeded = true;
        }
        else if (type == "scale_drift" || type == "shift_formant")
        {
            double val = 0.0;
            if (!parseNumericValue(opObj->getProperty("value"), val))
            {
                rollback();
                return {400, makeErrorJson(type + " requires a finite numeric 'value'.")};
            }

            StepRecord step;
            step.kind = (type == "scale_drift") ? StepRecord::Kind::Drift : StepRecord::Kind::Formant;
            std::set<juce::int64> seen;

            for (const auto id : ids)
            {
                if (!seen.insert(id).second)
                    continue;
                auto* note = project.findNoteById(id);
                if (note == nullptr || note->isRest())
                {
                    rollback();
                    return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
                }

                if (type == "scale_drift")
                {
                    const float oldVal = note->getPitchDrift();
                    const float newVal = juce::jlimit(-10.0f, 10.0f, static_cast<float>(val));
                    note->setPitchDrift(newVal);
                    step.floatEntries.push_back({id, oldVal, note->getPitchDrift()});
                }
                else
                {
                    const float oldVal = note->getFormantShift();
                    const float newVal = juce::jlimit(-12.0f, 12.0f, static_cast<float>(val));
                    note->setFormantShift(newVal);
                    step.floatEntries.push_back({id, oldVal, note->getFormantShift()});
                }

                // Never call setMidiNote() here: preserves lastNonMacroMidiNote and macroPitchCenter.
                note->markDirty();
                note->markSynthDirty();
                expandBounds(*note);
                modifiedIds.insert(id);
            }

            steps.push_back(std::move(step));
            anyRebuildNeeded = true;
            curvesDirtyInBatch = true;
            anyResynthNeeded = true;
        }
        else if (type == "set_gain")
        {
            double gainDb = 0.0;
            if (!parseNumericValue(opObj->getProperty("value"), gainDb))
            {
                rollback();
                return {400, makeErrorJson("set_gain requires a finite numeric 'value' (dB).")};
            }
            const float clampedDb = juce::jlimit(-60.0f, 24.0f, static_cast<float>(gainDb));

            std::vector<const Note*> constNotes;
            std::set<juce::int64> seen;
            StepRecord step;
            step.kind = StepRecord::Kind::Gain;

            for (const auto id : ids)
            {
                if (!seen.insert(id).second)
                    continue;
                auto* note = project.findNoteById(id);
                if (note == nullptr || note->isRest())
                {
                    rollback();
                    return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
                }
                constNotes.push_back(note);
                step.floatEntries.push_back({id, note->getVolumeDb(), clampedDb});
                modifiedIds.insert(id);
            }

            const auto [firstSample, lastSample] = projectgain::noteGainSpan(project, constNotes);
            step.gainFirstSample = firstSample;
            step.gainLastSample = lastSample;

            GainEditAction::applyChange(
                project,
                [&]() {
                    for (const auto& entry : step.floatEntries)
                    {
                        if (auto* note = project.findNoteById(entry.id))
                        {
                            note->setVolumeDb(entry.newVal);
                            note->setRenderedEdit(!note->isNeutralForOriginalWaveform());
                        }
                    }
                },
                firstSample,
                lastSample);

            steps.push_back(std::move(step));
        }
        else if (type == "split_at")
        {
            if (ids.size() != 1)
            {
                rollback();
                return {400, makeErrorJson("split_at requires exactly one note ID in 'ids'.")};
            }
            double splitSec = 0.0;
            if (!parseNumericValue(opObj->getProperty("value"), splitSec))
            {
                rollback();
                return {400, makeErrorJson("split_at requires a finite numeric 'value' (seconds).")};
            }

            if (curvesDirtyInBatch)
            {
                PitchCurveProcessor::rebuildBaseFromNotes(project);
                curvesDirtyInBatch = false;
            }

            auto* note = project.findNoteById(ids[0]);
            if (note == nullptr || note->isRest())
            {
                rollback();
                return {400, makeErrorJson("Note ID not found: " + juce::String(ids[0]))};
            }

            const double relativeSec = splitSec - context.timelineOffsetSeconds;
            const double splitFrameD = relativeSec * static_cast<double>(SAMPLE_RATE) / static_cast<double>(HOP_SIZE);
            const int maxFrameBound = std::max(project.getAudioData().getNumFrames(), note->getEndFrame());
            if (!std::isfinite(splitFrameD) || splitFrameD < 0.0 || splitFrameD > static_cast<double>(maxFrameBound))
            {
                rollback();
                return {400, makeErrorJson("Cannot split note " + juce::String(ids[0]) +
                                           " at " + juce::String(splitSec, 4) + "s (out of timeline bounds).")};
            }
            const int splitFrame = static_cast<int>(splitFrameD);
            expandBounds(*note);

            const auto beforeSplit = project.getNotes();
            const juce::int64 targetId = ids[0];
            std::set<juce::int64> beforeIds;
            for (const auto& n : beforeSplit)
                beforeIds.insert(n.getId());

            NoteSplitter splitter;
            splitter.setProject(&project);
            splitter.setUndoManager(nullptr);
            if (!splitter.splitNoteAtFrame(note, splitFrame))
            {
                rollback();
                return {400, makeErrorJson("Cannot split note " + juce::String(ids[0]) +
                                           " at " + juce::String(splitSec, 4) + "s (out of note bounds).")};
            }

            const auto& afterSplit = project.getNotes();
            StepRecord step;
            step.kind = StepRecord::Kind::Split;

            bool foundOriginal = false;
            for (const auto& n : beforeSplit)
            {
                if (n.getId() == targetId)
                {
                    step.originalNote = n;
                    foundOriginal = true;
                    break;
                }
            }
            bool foundFirst = false;
            bool foundSecond = false;
            for (const auto& n : afterSplit)
            {
                if (n.getId() == targetId)
                {
                    step.firstNote = n;
                    foundFirst = true;
                }
                else if (beforeIds.count(n.getId()) == 0)
                {
                    step.secondNote = n;
                    foundSecond = true;
                }
            }
            if (!foundOriginal || !foundFirst || !foundSecond)
            {
                rollback();
                return {500, makeErrorJson("Internal error capturing split undo state.")};
            }

            collectNeighbourDiffs(
                beforeSplit,
                afterSplit,
                {targetId, step.secondNote.getId()},
                step.neighboursBefore,
                step.neighboursAfter);

            expandBounds(step.firstNote);
            expandBounds(step.secondNote);
            steps.push_back(std::move(step));
            modifiedIds.insert(targetId);
            anyRebuildNeeded = true;
            curvesDirtyInBatch = true;
            anyNoteListChanged = true;
        }
        else if (type == "merge_ids")
        {
            if (ids.size() < 2)
            {
                rollback();
                return {400, makeErrorJson("merge_ids requires at least two note IDs in 'ids'.")};
            }

            if (curvesDirtyInBatch)
            {
                PitchCurveProcessor::rebuildBaseFromNotes(project);
                curvesDirtyInBatch = false;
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
                    rollback();
                    return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
                }
                ordered.emplace_back(note->getStartFrame(), id);
                expandBounds(*note);
            }
            if (ordered.size() < 2)
            {
                rollback();
                return {400, makeErrorJson("merge_ids requires at least two distinct note IDs.")};
            }
            std::sort(ordered.begin(), ordered.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            NoteSplitter splitter;
            splitter.setProject(&project);
            splitter.setUndoManager(nullptr);

            const juce::int64 anchorId = ordered[0].second;
            for (size_t i = 1; i < ordered.size(); ++i)
            {
                const juce::int64 secondId = ordered[i].second;
                const auto beforeMerge = project.getNotes();
                auto* first = project.findNoteById(anchorId);
                auto* second = project.findNoteById(secondId);
                if (first == nullptr || second == nullptr || !splitter.mergeNotes(first, second))
                {
                    rollback();
                    return {400, makeErrorJson("Notes are not adjacent/mergeable for merge_ids.")};
                }

                const auto& afterMerge = project.getNotes();
                StepRecord step;
                step.kind = StepRecord::Kind::Merge;
                bool foundFirst = false;
                bool foundSecond = false;
                bool foundMerged = false;
                for (const auto& n : beforeMerge)
                {
                    if (n.getId() == anchorId)
                    {
                        step.firstNote = n;
                        foundFirst = true;
                    }
                    else if (n.getId() == secondId)
                    {
                        step.secondNote = n;
                        foundSecond = true;
                    }
                }
                for (const auto& n : afterMerge)
                {
                    if (n.getId() == anchorId)
                    {
                        step.mergedNote = n;
                        foundMerged = true;
                        break;
                    }
                }
                if (!foundFirst || !foundSecond || !foundMerged)
                {
                    rollback();
                    return {500, makeErrorJson("Internal error capturing merge undo state.")};
                }
                collectNeighbourDiffs(
                    beforeMerge,
                    afterMerge,
                    {anchorId, secondId},
                    step.neighboursBefore,
                    step.neighboursAfter);

                expandBounds(step.mergedNote);
                steps.push_back(std::move(step));
                modifiedIds.insert(anchorId);
                modifiedIds.insert(secondId);
            }
            anyRebuildNeeded = true;
            curvesDirtyInBatch = true;
            anyNoteListChanged = true;
        }
        else
        {
            rollback();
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

    if (undoManager != nullptr && !steps.empty())
    {
        auto action = std::make_unique<IpcEditUndoAction>(
            context.hostAlive,
            context.resolveProject,
            context.onChanged,
            std::move(steps),
            undoName,
            context.regionKey);
        undoManager->addAction(std::move(action));
    }

    if (context.onChanged)
        context.onChanged(project, anyNoteListChanged, anyResynthNeeded);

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
    const EditContext& context)
{
    auto* rootObj = requestJson.getDynamicObject();
    if (rootObj == nullptr)
        return {400, makeErrorJson("Request body must be a JSON object.")};

    if (context.isInteractiveDragActive)
        return {409, makeErrorJson("Cannot quantize notes while an interactive UI drag or modal preview is active.")};

    const bool hasCenter = rootObj->hasProperty("center_pct");
    const bool hasDrift = rootObj->hasProperty("drift_pct");
    if (!hasCenter && !hasDrift)
        return {400, makeErrorJson("At least one of 'center_pct' or 'drift_pct' must be provided.")};

    double centerPct = 0.0;
    if (hasCenter)
    {
        if (!parseNumericValue(rootObj->getProperty("center_pct"), centerPct))
            return {400, makeErrorJson("Field 'center_pct' must be a finite number (0-100).")};
        centerPct = juce::jlimit(0.0, 100.0, centerPct);
    }

    double driftPct = 0.0;
    if (hasDrift)
    {
        if (!parseNumericValue(rootObj->getProperty("drift_pct"), driftPct))
            return {400, makeErrorJson("Field 'drift_pct' must be a finite number (0-100).")};
        driftPct = juce::jlimit(0.0, 100.0, driftPct);
    }

    const bool hasNoteIds = rootObj->hasProperty("note_ids");
    std::vector<Note*> targetNotes;
    if (hasNoteIds)
    {
        std::vector<juce::int64> ids;
        juce::String idErr;
        if (!parseIdArray(rootObj->getProperty("note_ids"), ids, idErr))
            return {400, makeErrorJson(idErr)};

        if (ids.empty())
        {
            auto res = std::make_unique<juce::DynamicObject>();
            res->setProperty("ok", true);
            res->setProperty("notes_modified", 0);
            res->setProperty("center_pct", hasCenter ? juce::var(centerPct) : juce::var());
            res->setProperty("drift_pct", hasDrift ? juce::var(driftPct) : juce::var());
            return {200, juce::var(res.release())};
        }

        std::set<juce::int64> seen;
        for (const auto id : ids)
        {
            if (!seen.insert(id).second)
                continue;
            auto* note = project.findNoteById(id);
            if (note == nullptr || note->isRest())
                return {400, makeErrorJson("Note ID not found: " + juce::String(id))};
            targetNotes.push_back(note);
        }
    }
    else
    {
        for (auto& note : project.getNotes())
        {
            if (!note.isRest())
                targetNotes.push_back(&note);
        }
    }

    std::uint16_t scaleMask = 0x0FFFu;
    if (rootObj->hasProperty("scale_pcs"))
    {
        const auto& scalePcsVar = rootObj->getProperty("scale_pcs");
        const auto* pcsArr = scalePcsVar.getArray();
        if (pcsArr == nullptr)
            return {400, makeErrorJson("Field 'scale_pcs' must be an array of pitch classes (0-11).")};

        if (pcsArr->isEmpty())
            return {400, makeErrorJson("Field 'scale_pcs' must not be empty.")};

        scaleMask = 0;
        for (const auto& pcVar : *pcsArr)
        {
            juce::int64 pc64 = 0;
            if (!parseStrictInt64(pcVar, pc64))
                return {400, makeErrorJson("Every entry in 'scale_pcs' must be an exact integer 0-11.")};
            if (pc64 < 0 || pc64 > 11)
                return {400, makeErrorJson("Pitch class out of range (expected 0-11): " + juce::String(pc64))};
            scaleMask |= static_cast<std::uint16_t>(1u << static_cast<int>(pc64));
        }
    }

    std::vector<QuantizeEntry> entries;
    entries.reserve(targetNotes.size());

    const float centerStrength = static_cast<float>(centerPct);
    const float targetDrift = 1.0f - static_cast<float>(driftPct) / 100.0f;

    for (auto* note : targetNotes)
    {
        QuantizeEntry e;
        e.id = note->getId();
        e.oldMidi = note->getMidiNote();
        e.oldLastNonMacro = note->getLastNonMacroMidiNote();
        e.oldPitchOffset = note->getPitchOffset();
        e.oldMacroCenter = note->getMacroPitchCenter();
        e.oldDrift = note->getPitchDrift();

        if (hasCenter)
        {
            const float sourceAdjusted = e.oldLastNonMacro + e.oldPitchOffset;
            const float snapped = snapMidiToPitchClassMask(sourceAdjusted, scaleMask);
            const float correctedAdjusted = juce::jlimit(
                static_cast<float>(MIN_MIDI_NOTE),
                static_cast<float>(MAX_MIDI_NOTE),
                snapped + (sourceAdjusted - snapped) * ((100.0f - centerStrength) / 100.0f));
            // Preserve pitchOffset so repeated quantize calls (e.g. 80% -> 0%) never drop it.
            e.newPitchOffset = e.oldPitchOffset;
            e.newMidi = correctedAdjusted - e.oldPitchOffset;
            e.newMacroCenter = centerStrength;
        }
        else
        {
            e.newMidi = e.oldMidi;
            e.newPitchOffset = e.oldPitchOffset;
            e.newMacroCenter = e.oldMacroCenter;
        }

        e.newDrift = hasDrift ? targetDrift : e.oldDrift;
        entries.push_back(e);
    }

    const bool quantizeAllNotes = !hasNoteIds;
    const float oldProjectCenter = project.getPitchCenter();
    const float newProjectCenter = (hasCenter && quantizeAllNotes) ? centerStrength : oldProjectCenter;

    if (!entries.empty())
    {
        auto action = std::make_unique<IpcQuantizeUndoAction>(
            context.hostAlive,
            context.resolveProject,
            context.onChanged,
            std::move(entries),
            oldProjectCenter,
            newProjectCenter,
            hasCenter,
            hasCenter && quantizeAllNotes,
            hasDrift,
            context.regionKey);
        if (!action->applyInitial())
            return {409, makeErrorJson("Active project could not be resolved for quantization.")};
        if (undoManager != nullptr)
            undoManager->addAction(std::move(action));
        if (context.onChanged)
            context.onChanged(project, false, true);
    }

    auto res = std::make_unique<juce::DynamicObject>();
    res->setProperty("ok", true);
    res->setProperty("notes_modified", static_cast<int>(targetNotes.size()));
    res->setProperty("center_pct", hasCenter ? juce::var(centerPct) : juce::var());
    res->setProperty("drift_pct", hasDrift ? juce::var(driftPct) : juce::var());
    return {200, juce::var(res.release())};
}

} // namespace pitchnet::ipc
