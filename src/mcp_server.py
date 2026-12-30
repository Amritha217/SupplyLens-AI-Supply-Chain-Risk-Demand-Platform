from mcp.server.fastmcp import FastMCP
import chat  # reuses the tools you already built

server = FastMCP("supplylens")

for item in (chat.delay_risk, chat.demand_forecast, chat.order_facts, chat.query_orders):
    server.add_tool(item.func, name=item.name, description=item.description)

if __name__ == "__main__":
    server.run()  # stdio