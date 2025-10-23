# ---------------- Step 0: Importing necessary libraries ----------------
# Standard typing helpers (not strictly required here but useful for annotations)
from typing import List, Sequence

# LangChain message types
# - BaseMessage: generic message class used by the graph framework
# - HumanMessage: concrete message type representing user/human utterances
from langchain_core.messages import BaseMessage, HumanMessage

# MessageGraph utilities from your 'langgraph' package
# - END is a sentinel used to indicate "stop the graph" in conditional callbacks
# - MessageGraph is the graph builder/runner that lets you add nodes, edges and compile
from langgraph.graph import END, MessageGraph

# These are your pre-built chains that will be invoked inside graph nodes.
# - generation_chain: expected to take {"messages": <list-of-messages>} and return a generated result
# - reflection_chain: expected to take {"messages": <list-of-messages>} and return a reflection/result
# (They must be defined elsewhere in your project and conform to .invoke() interface.)
from chains import generation_chain, reflection_chain


# ---------------- Step 1: Create the message graph ----------------
# Instantiate an empty MessageGraph which we will populate with nodes and edges
graph = MessageGraph()


# ---------------- Step 2: Define node names (constants) ----------------
# Use constants for node names to avoid hard-to-find typos when referencing nodes.
REFLECT = "reflect"
GENERATE = "generate"


# ---------------- Step 3: Define node callback functions ----------------
# Each node function receives the current state (usually a list of messages)
# and returns whatever the graph runtime expects for that node type.
# In this example we use .invoke(...) on LangChain-style chains.

def generate_node(state):
    """
    Node function for the GENERATE node.
    - `state` is expected to be a sequence/list of message objects (e.g., HumanMessage, BaseMessage).
    - We call the generation_chain, passing the messages as the chain expects.
    - The chain's invoke() result is returned directly to the graph runtime.
    """
    # Pass the messages (state) as input to your generation chain.
    return generation_chain.invoke({
        "messages": state
    })


def reflect_node(state):
    """
    Node function for the REFLECT node.
    - Calls the reflection_chain with the current state.
    - Wraps the chain's textual response into a HumanMessage instance before returning.
      (This makes the reflect node return a message object, consistent with how the graph
       might expect new messages to be appended to the state.)
    - Note: we return a list containing a HumanMessage so the graph can append new message(s).
    """
    response = reflection_chain.invoke({
        "messages": state
    })
    # Wrap the plain text response in a HumanMessage object so subsequent nodes see messages
    return [HumanMessage(content=response)]


# ---------------- Step 4: Register nodes with the graph ----------------
# Registering a node tells the graph which function to run when that node is executed.
graph.add_node(GENERATE, generate_node)
graph.add_node(REFLECT, reflect_node)


# ---------------- Step 5: Set the entry point ----------------
# The entry point is the first node that will run when the graph is invoked.
graph.set_entry_point(GENERATE)


# ---------------- Step 6: Define a conditional function to control flow ----------------
def should_continue(state):
    """
    Conditional callback used by the graph to decide the next edge from GENERATE.
    - If we have more than 4 messages in the `state`, return END to signal termination.
      (END is a special sentinel imported from langgraph.graph)
    - Otherwise, return the name of the next node to execute ("reflect").
    - This is where you encode stopping criteria (length, specific tokens, or other heuristics).
    """
    # State is typically a list of messages; adjust the threshold (4) as needed.
    if len(state) > 4:
        # Returning END tells the graph runtime to stop following further edges from this node.
        return END
    # Otherwise continue to the REFLECT node
    return REFLECT
 

# ---------------- Step 7: Wire edges between nodes ----------------
# Add a conditional edge from GENERATE that uses should_continue to decide what comes next.
# Internally, when GENERATE finishes, the graph will call should_continue(state) and:
# - if it returns END -> the graph will stop
# - otherwise it will take the returned node name as the next node
graph.add_conditional_edges(GENERATE, should_continue)

# Add a simple directed edge from REFLECT back to GENERATE (a loop)
# This creates a generate -> reflect -> generate cycle (until should_continue returns END)
graph.add_edge(REFLECT, GENERATE)


# ---------------- Step 8: Compile the graph into an runnable app ----------------
# compile() prepares the graph structure and returns an object (app) you can invoke.
# The compiled app contains helpful utilities (e.g., get_graph()) and an invoke() method.
app = graph.compile()


# ---------------- Step 9: Visualize the compiled graph (optional but useful) ----------------
# Print a mermaid graph diagram to visualize the nodes and edges — handy for debugging.
# Many graph libraries provide mermaid or DOT output so you can paste into an online renderer.
print(app.get_graph().draw_mermaid())

# Print a simple ASCII diagram of the graph as another quick visual check.
app.get_graph().print_ascii()


# ---------------- Step 10: Invoke the graph with an initial message ----------------
# Prepare an initial HumanMessage to start the conversation / state.
# The app.invoke(...) call will start at the entry point and follow the nodes/edges you defined.
responce = app.invoke(HumanMessage(content="AI Agents taking over content creation"))

# ---------------- Step 11: Print the result ----------------
# NOTE: the variable name `responce` is a typo of "response" — it won't break execution,
# but you may want to rename it to `response` for clarity.
print(responce)
