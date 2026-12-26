"""Parts of `InferenceService`, split out of `inference_service.py` (A29). Import the service from there.

The service module is imported first, so importing one of these mixins directly still loads the
service (which imports every mixin) in the one order that has no circular-import failure.
"""

import miserver.services.inference_service  # noqa: F401
