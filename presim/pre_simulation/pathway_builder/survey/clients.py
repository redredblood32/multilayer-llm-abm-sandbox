"""Provider and retrieval configuration shared by survey execution versions."""
from pre_simulation.pathway_builder.llm.llm_router_memory_pathway import LLMrouter
from pre_simulation.pathway_builder.retrieval.chat_rag import ChatRAGSettings
from .harness.calls import Cancelled


class CancellationGuardedClient:
    """Guard shared-planner calls without coupling them to chat execution."""
    def __init__(self, client, should_cancel):
        self.client, self.should_cancel = client, should_cancel

    def generate(self, *args, **kwargs):
        if self.should_cancel():
            raise Cancelled("Survey cancelled")
        result = self.client.generate(*args, **kwargs)
        if self.should_cancel():
            raise Cancelled("Survey cancelled")
        return result

    def __getattr__(self, name):
        return getattr(self.client, name)


def build_client(descriptor):
    return LLMrouter(request_timeout=int(descriptor.get("timeout", 120) or 120)).bind_provider(
        str(descriptor["provider"]), str(descriptor["model"]))


def settings(payload):
    return ChatRAGSettings.from_payload(payload)
