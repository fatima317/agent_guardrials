from agents import Agent, Runner, OpenAIChatCompletionsModel, set_tracing_disabled
from openai import AsyncOpenAI
import os
from dotenv import load_dotenv
from pydantic import BaseModel
from agents import input_guardrail, output_guardrail, RunContextWrapper, TResponseInputItem, GuardrailFunctionOutput, InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered
import chainlit as cl

load_dotenv()
set_tracing_disabled(disabled=True)

gemini_api_key = os.getenv("GEMINI_API_KEY")

client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=client
)

class OutputPython(BaseModel):
    is_python_related: bool
    reasoning: str

input_guardrails_agent = Agent(
    name="input Guardrail Checker",
    instructions="Check if the user question is related to python programming. If it is, answer with True and provide reasoning. If not, answer with False and provide reasoning.",
    model=model,
    output_type=OutputPython
)

@input_guardrail
async def input_python_guardrail(
    ctx: RunContextWrapper, agent: Agent, input: str | list[TResponseInputItem]
)-> GuardrailFunctionOutput:
    result = await Runner.run(
        input_guardrails_agent,
        input
    )
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_python_related
    )

class MessageOutput(BaseModel):
    response: str

class PythonOutput(BaseModel):
    is_python_related: bool
    reasoning: str

output_guardrails_agent = Agent(
    name="output Guardrail Checker",
    instructions="Check if the output response is related to python programming.",
    output_type=PythonOutput,
    model=model
)
@output_guardrail
async def output_python_guardrail(
    ctx: RunContextWrapper, agent: Agent, output: MessageOutput
)-> GuardrailFunctionOutput:
    output_result = await Runner.run(
        output_guardrails_agent,
        output
    )
    return GuardrailFunctionOutput(
        output_info=output_result.final_output,
        tripwire_triggered=not output_result.final_output.is_python_related
    )


main_agent = Agent(
    name="Python Expert Agent",
    instructions="You are a python programming expert. Answer the user's questions related to python programming. If the question is not related to python programming, refuse to answer and state that you only answer questions related to python programming.",
    model=model,
    input_guardrails=[input_python_guardrail],
    output_guardrails=[output_python_guardrail]
)

@cl.on_chat_start
async def on_chat_start():
    await cl.Message(content="I am ready to assist you!").send()

@cl.on_message
async def on_message(message: cl.Message):
    try:
        result = await Runner.run(
            main_agent,
            input=message.content
        )
        await cl.Message(content=result.final_output).send()
    except InputGuardrailTripwireTriggered:
        await cl.Message(content="Sorry, I can only answer questions related to python programming.").send()
    except OutputGuardrailTripwireTriggered:
        await cl.Message(content="Sorry, I can only answer questions related to python programming.").send()