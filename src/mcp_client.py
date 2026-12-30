import asyncio, sys
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

async def main():
    client = MultiServerMCPClient({"supplylens": {
        "command": sys.executable,
        "args": [str(ROOT / "src" / "mcp_server.py")],
        "transport": "stdio"}})
    tools = await client.get_tools()
    print("MCP tools:", [t.name for t in tools])

    agent = create_agent(ChatGroq(model="openai/gpt-oss-20b", temperature=0), tools=tools,
                         system_prompt="Answer only from tool results.")
    result = await agent.ainvoke({"messages": [("user", "Is order 66598 risky?")]})
    print(result["messages"][-1].content)

asyncio.run(main())