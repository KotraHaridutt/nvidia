from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig


class GraphSummarizerConfig(FunctionBaseConfig, name="graph_summarizer"):
    """Analyze and summarize chart data."""
    llm_name: LLMRef = Field(description="The name of the LLM to use for the graph summarizer.")


@register_function(config_type=GraphSummarizerConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def graph_summarizer_function(config: GraphSummarizerConfig, builder: Builder):
    """Analyze chart data and provide natural language summaries."""
    import base64

    from langchain_core.messages import HumanMessage

    llm = await builder.get_llm(config.llm_name, wrapper_type=LLMFrameworkEnum.LANGCHAIN)

    async def _graph_summarizer(image_path: str) -> str:
        """
        Analyze chart data and provide insights and summaries.

        Args:
            image_path: The path to the image to analyze

        Returns:
            String containing analysis and insights
        """

        def encode_image(image_path: str) -> str:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')

        base64_image = encode_image(image_path)

        # Create a multimodal message with text and image
        message = HumanMessage(
            content=[
                {"type": "text", "text": "Please summarize the key insights from this graph in natural language."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
            ]
        )

        # Invoke the LLM with the multimodal message
        response = await llm.ainvoke([message])
        return response.content

    yield FunctionInfo.from_fn(
        _graph_summarizer,
        description=("This tool can be used to summarize the key insights from a graph in natural language. "
                     "It takes in the path to an image and returns a summary of the key insights from the graph."))
