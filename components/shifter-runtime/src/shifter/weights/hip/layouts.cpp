#include "shifter/weights/hip/layouts.h"

#include "shifter/weights/hip/formats.h"
#include "shifter/weights/hip/schema.h"

namespace shifter_native::artifact {

WeightGeometry describe_tensor(const TensorObject& object) {
    try {
        auto geometry =
            weight_geometry(parse_format(object.format), parse_layout(object.layout), object.shape, object.bytes);
        if (geometry.bytes != object.bytes || object.offset % geometry.alignment) {
            throw ArtifactError("encoded size or object alignment differs from layout");
        }
        return geometry;
    } catch (const std::exception& error) { throw ArtifactError(object.id + ": " + error.what()); }
}

} // namespace shifter_native::artifact
