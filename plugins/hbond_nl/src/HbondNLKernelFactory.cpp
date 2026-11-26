/* -------------------------------------------------------------------------- *
 * Registers the neighbour-list CustomHbondForce kernel with OpenMM's CUDA     *
 * platform.  Loading this library replaces the stock kernel for every         *
 * CustomHbondForce; no change to the System or to Python code is needed.      *
 * -------------------------------------------------------------------------- */

#include "HbondNLKernel.h"
#include "CudaContext.h"
#include "CudaPlatform.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/windowsExport.h"

using namespace OpenMM;

namespace HbondNLPlugin {

class HbondNLKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const {
        CudaPlatform::PlatformData& data = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
        if (data.contexts.size() > 1)
            throw OpenMMException("HbondNL: the plugin supports a single CUDA device; do not load it for multi-GPU runs");
        CudaContext& cu = *data.contexts[0];
        if (name == CalcCustomHbondForceKernel::Name())
            return new HbondNLKernel(name, platform, cu, context.getSystem());
        throw OpenMMException((std::string("HbondNL: tried to create kernel with illegal kernel name '")+name+"'").c_str());
    }
};

} // namespace HbondNLPlugin

extern "C" OPENMM_EXPORT void registerPlatforms() {
}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    try {
        Platform& platform = Platform::getPlatformByName("CUDA");
        platform.registerKernelFactory(CalcCustomHbondForceKernel::Name(), new HbondNLPlugin::HbondNLKernelFactory());
    }
    catch (std::exception& ex) {
        // The CUDA platform is not available, so there is nothing to replace.
    }
}
