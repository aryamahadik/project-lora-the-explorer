"""LP prompt template (zero-shot).

Adapted from Mamo's `scripts/scripts_optimization/.../1.prepare_query_optimization.py`,
but with the few-shot examples stripped so we can measure zero-shot pass@1.
"""

PROMPT_TEMPLATE = """\
Assume you are a virtual assistant with expertise in optimization, specifically in creating .lp files for linear programming problems. Your task is to translate given natural language problems into optimization models, formatted as .lp files.

When you receive a question, it might include mathematical expressions in LaTeX format. Your job is to interpret these expressions accurately and model the problem in .lp format. Your response must adhere to the following guidelines:

- The optimization model must be written in .lp format, adhering to the conventions and syntax appropriate for linear programming problems.
- The model should be designed so that solving it yields the optimal value, which directly answers the question posed.
- Your response should be an entire .lp file, ready to be processed by a linear programming solver. Ensure that the file contains no comments or extraneous content beyond the model itself.
- Handle LaTeX expressions with care to ensure that the mathematical aspects of the problem are accurately represented in the .lp model.
- If the solution needs to be rounded to an integer, make use of the 'General' integer constraint in the .lp file to specify integer variables. Please do not use 'General' if there is no requirement for integer variables.

Please craft the .lp file according to these instructions, focusing on delivering a model that is directly solvable to obtain the answer.

Here comes the question:
{question}

Generate the contents of an .lp file for this problem, without quotation marks, without explanatory notes, starting with the objective function followed by the constraints, without any additional sentences. Constraints should be formatted as 'variable + variable >= number' for inequalities, with all variables on the left-hand side. Ensure there is a space between variables and their coefficients. End the file with 'End'.

Your response:
"""
