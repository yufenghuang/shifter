"""Shifter-owned on-disk identifiers for the GGUF v0.1 dense SQ profile."""

import json

SCHEMA = "shifter-ggml-0.1"
PROFILE = "qwen35-dense-sq"
INT_PROFILE = "qwen35-dense-int"
FIXTURE_PROFILE = "projection-fixture"
MTP_PROPOSAL_KEY = "shifter.mtp_proposal"

# File IDs are distinct from an engine's internal GGML enum indexes.
SQ_TYPE_IDS = {bits: 0x7F020000 + bits for bits in (4, 5, 6)}
CHANNEL_INT8_TYPE_ID = 0x7F020008
SHI4_TYPE_ID = 0x7F010001
DENSE_TYPES = {
    SQ_TYPE_IDS[4]: (32, 17),
    SQ_TYPE_IDS[5]: (32, 21),
    CHANNEL_INT8_TYPE_ID: (1, 1),
}
TYPE_BITS = {SQ_TYPE_IDS[4]: 4, SQ_TYPE_IDS[5]: 5, CHANNEL_INT8_TYPE_ID: 8}
GROUP_TYPES = {4: 0x7f010004, 5: 0x7f010005, 6: 0x7f010006, 8: 0x7f010008}
# Groupwise FP16-scale integer codecs lie outside Shifter's tensor types. They stay recognized so
# that an artifact carrying them is told to convert offline instead of being misread.
GROUPED_CODECS = frozenset(f"int{b}-g{32 if b == 8 else 64}-fp16-v1" for b in GROUP_TYPES)
REQUIRED_FEATURES = ("channel-scales-v1", "signed-h512-v1", "row-domains-v1")



def groupwise_conversion_error(name, codec):
    return ValueError(f"groupwise integer weights require offline conversion before serving: "
                      f"{name} ({codec})")


def read_json_object(value):
    def unique_object(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = item
        return result

    def reject_number(number):
        raise ValueError(f"invalid number {number}")

    result = json.loads(value, object_pairs_hook=unique_object, parse_constant=reject_number)
    if not isinstance(result, dict):
        raise ValueError("GGUF metadata must contain a JSON object")
    return result


def read_mtp_proposal(values, *, has_nextn):
    if MTP_PROPOSAL_KEY not in values:
        return None
    if not has_nextn:
        raise ValueError("GGUF MTP proposal requires a NextN block")
    from .adapters.sq.proposal_format import shortlist

    proposal = read_json_object(values[MTP_PROPOSAL_KEY])
    shortlist(proposal)
    return proposal


def read_metadata(directory, profile, *, required=REQUIRED_FEATURES):
    """Read typed metadata and accept exactly the features implemented by this reader."""
    profiles = (profile,) if isinstance(profile, str) else profile
    values = {}
    kinds = {}
    for key, kind in directory.fields():
        kinds[key] = kind
        if key == MTP_PROPOSAL_KEY and kind != 8:
            raise ValueError("GGUF MTP proposal metadata must be a string")
        if key == "shifter.required_features" and (kind != 9 or directory.array_subtype() != 8):
            raise ValueError("Shifter GGUF required features must be a string array")
        if key.startswith("shifter.projection."):
            if key.endswith((".rows", ".arithmetic")) and (kind != 9 or directory.array_subtype() != 4):
                raise ValueError(f"Shifter GGUF projection metadata must be a UINT32 array: {key}")
            if key.endswith(".parts") and (kind != 9 or directory.array_subtype() != 8):
                raise ValueError(f"Shifter GGUF projection parts must be a string array: {key}")
            if key.endswith(".hadamard_block") and kind != 4:
                raise ValueError(f"Shifter GGUF Hadamard block must be UINT32: {key}")
        values[key] = directory.value(kind)
    if values.get("shifter.schema") != SCHEMA:
        raise ValueError("unsupported Shifter GGUF schema")
    if values.get("shifter.profile") not in profiles:
        raise ValueError("unsupported Shifter GGUF profile")
    features = values.get("shifter.required_features")
    if not isinstance(features, list) or sorted(features) != sorted(required):
        raise ValueError("missing, duplicate or unsupported Shifter GGUF required features")
    if values.get("general.alignment", 32) != 32 or kinds.get("general.alignment", 4) != 4:
        raise ValueError("Shifter GGUF requires 32-byte alignment")
    return values
