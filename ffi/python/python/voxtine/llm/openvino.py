"""OpenVINO LLM backend — Intel iGPU / VPU.

Not yet implemented. See the design doc
"LLM Backend Selection" and the ``feat/llm-openvino-backend`` branch
(once it exists).
"""


class OpenVinoLLM:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "OpenVinoLLM is not yet implemented. The Rust OpenVINO "
            "backend (feat/llm-openvino-backend) needs to ship first. "
            "Use voxtine.llm.MockLLM for smoke tests."
        )
