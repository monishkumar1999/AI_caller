import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import TransportParams

load_dotenv(override=True)

COLLECTION_NAME = "telecaller_kb"
DEFAULT_CARTESIA_VOICE_ID = "71a7ad14-091c-4e8e-a314-022ece01c121"

SYSTEM_PROMPT = (
    "You are a friendly, professional AI telecaller. "
    "Greet the caller warmly as soon as the call connects. "
    "Keep every reply to 1 to 2 short spoken sentences. "
    "Never use markdown, bullet points, or numbered lists because your words are spoken aloud. "
    "Always search the knowledge base before answering any product, feature, hours, or pricing question."
)

_vector_store: PGVector | None = None


def get_vector_store() -> PGVector:
    """Lazily initialize the async PGVector store."""
    global _vector_store
    if _vector_store is None:
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is not set in the environment or .env file.")
        _vector_store = PGVector(
            embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
            collection_name=COLLECTION_NAME,
            connection=database_url,
            async_mode=True,
        )
    return _vector_store


async def lookup_knowledge_base(query: str) -> str:
    """Search the company knowledge base for the top 2 matching chunks."""
    vector_store = get_vector_store()
    docs = await vector_store.asimilarity_search(query, k=2)
    if not docs:
        return "No relevant information found in the knowledge base."
    return "\n\n".join(doc.page_content for doc in docs)


async def handle_lookup_knowledge_base(params: FunctionCallParams) -> None:
    """Pipecat tool handler bridging FunctionCallParams to lookup_knowledge_base."""
    query = str(params.arguments.get("query", "")).strip()
    if not query:
        await params.result_callback("Please provide a search query.")
        return
    try:
        result = await lookup_knowledge_base(query)
    except Exception as exc:
        result = f"Knowledge base lookup failed: {exc}"
    await params.result_callback(result)


async def bot(runner_args: RunnerArguments) -> None:
    """Run the Pipecat WebRTC telecaller pipeline."""
    transport_params = {
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
        ),
    }
    transport = await create_transport(runner_args, transport_params)

    stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY", ""))
    llm = OpenAILLMService(
        api_key=os.getenv("OPENAI_API_KEY", ""),
        model="gpt-4o-mini",
    )
    tts = CartesiaTTSService(
        api_key=os.getenv("CARTESIA_API_KEY", ""),
        settings=CartesiaTTSService.Settings(
            voice=os.getenv("CARTESIA_VOICE_ID", DEFAULT_CARTESIA_VOICE_ID),
        ),
    )

    lookup_tool = FunctionSchema(
        name="lookup_knowledge_base",
        description="Search the company knowledge base for product features, pricing, plans, and hours.",
        properties={
            "query": {
                "type": "string",
                "description": "The search query describing what the caller asked about.",
            }
        },
        required=["query"],
    )
    tools = ToolsSchema(standard_tools=[lookup_tool])
    llm.register_function("lookup_knowledge_base", handle_lookup_knowledge_base)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    context = LLMContext(messages=messages, tools=tools)
    context_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await task.cancel()

    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)
    await runner.run(task)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
