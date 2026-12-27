#pragma once

#include "../JuceHeader.h"
#include "../Models/Project.h"

#include <cmath>

namespace pitchnet::ipc
{

struct CaptureRegionInfo
{
    juce::int64 startSample = 0;
    juce::int64 endSample = 0;
    double startSec = 0.0;
    double endSec = 0.0;
    double sampleRate = 44100.0;
    bool dirty = false;
    bool hasProcessed = false;
};

struct InstanceMetadata
{
    juce::String uuid;
    int pid = 0;
    int port = 0;
    juce::String trackName = "PitchNet";
    juce::String format = "Unknown";
    double sampleRate = 44100.0;
    juce::String role = "primary";
    bool araBound = false;
    juce::StringArray araRoles;
    bool hasEditor = false;
    bool hasProject = false;
    int noteCount = 0;
};

inline int countNonRestNotes(const Project* project)
{
    if (project == nullptr)
        return 0;
    int count = 0;
    for (const auto& note : project->getNotes())
    {
        if (!note.isRest())
            ++count;
    }
    return count;
}

inline bool parseStrictInt64(const juce::var& value, juce::int64& out)
{
    if (value.isBool() || value.isVoid() || value.isUndefined() ||
        value.isString() || value.isArray() || value.isObject())
        return false;

    if (value.isInt() || value.isInt64())
    {
        out = static_cast<juce::int64>(value);
        return true;
    }

    if (value.isDouble())
    {
        const double d = static_cast<double>(value);
        constexpr double kMaxExactInt = 9007199254740992.0; // 2^53
        if (!std::isfinite(d) || std::trunc(d) != d || d < -kMaxExactInt || d > kMaxExactInt)
            return false;
        out = static_cast<juce::int64>(d);
        return true;
    }

    return false;
}

inline juce::String keyRootToName(int root)
{
    static constexpr const char* kNames[12] = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
    };
    const int normalized = ((root % 12) + 12) % 12;
    return kNames[normalized];
}

inline juce::String scaleModeToString(ScaleMode mode)
{
    switch (mode)
    {
        case ScaleMode::Major:            return "major";
        case ScaleMode::Minor:            return "minor";
        case ScaleMode::Dorian:           return "dorian";
        case ScaleMode::Phrygian:         return "phrygian";
        case ScaleMode::Lydian:           return "lydian";
        case ScaleMode::Mixolydian:       return "mixolydian";
        case ScaleMode::Locrian:          return "locrian";
        case ScaleMode::Blues:            return "blues";
        case ScaleMode::HarmonicMinor:    return "harmonic_minor";
        case ScaleMode::MelodicMinor:     return "melodic_minor";
        case ScaleMode::MajorPentatonic:  return "major_pentatonic";
        case ScaleMode::MinorPentatonic:  return "minor_pentatonic";
        case ScaleMode::PhrygianDominant: return "phrygian_dominant";
        case ScaleMode::WholeTone:        return "whole_tone";
        case ScaleMode::Chromatic:        return "chromatic";
        case ScaleMode::None:             return "chromatic";
    }
    return "chromatic";
}

inline juce::File getDefaultInstancesDir()
{
    const auto envDir = juce::SystemStats::getEnvironmentVariable("PITCHNET_IPC_DIR", {});
    if (envDir.isNotEmpty())
        return juce::File(envDir);

#if JUCE_WINDOWS
    return juce::File::getSpecialLocation(juce::File::tempDirectory)
        .getChildFile("pitchnet")
        .getChildFile("instances");
#else
    return juce::File("/tmp/pitchnet/instances");
#endif
}

inline juce::var metadataToJson(const InstanceMetadata& meta)
{
    auto obj = std::make_unique<juce::DynamicObject>();
    obj->setProperty("uuid", meta.uuid);
    obj->setProperty("pid", meta.pid);
    obj->setProperty("port", meta.port);
    obj->setProperty("track_name", meta.trackName);
    obj->setProperty("format", meta.format);
    obj->setProperty("sample_rate", meta.sampleRate);
    obj->setProperty("role", meta.role);
    obj->setProperty("ara_bound", meta.araBound);
    juce::Array<juce::var> rolesArray;
    for (const auto& r : meta.araRoles)
        rolesArray.add(r);
    obj->setProperty("ara_roles", juce::var(rolesArray));
    obj->setProperty("has_editor", meta.hasEditor);
    obj->setProperty("has_project", meta.hasProject);
    obj->setProperty("note_count", meta.noteCount);
    return juce::var(obj.release());
}

inline juce::var makeErrorJson(const juce::String& message)
{
    auto obj = std::make_unique<juce::DynamicObject>();
    obj->setProperty("ok", false);
    obj->setProperty("error", message);
    return juce::var(obj.release());
}

} // namespace pitchnet::ipc
