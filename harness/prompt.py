"""ODE prompt template.

Lifted from Mamo's `scripts/scripts_ode/mamo_script_ode/1.prepare_query_ode.py`
so that our numbers are directly comparable to Mamo's published results.
"""

PROMPT_TEMPLATE = """\
Assume you are a virtual assistant with expertise in ordinary differential equations (ODEs), particularly in formulating ODE models from natural language descriptions and solving them using Python's `solve_ivp`, `odeint` from SciPy, and `dsolve` from SymPy. Your primary task is to convert the given natural language problems into ODE models and then apply ODE solvers to find the solutions.

When you receive a question, it will often contain mathematical expressions in LaTeX format, which you need to interpret accurately. Your response must be in the form of Python code that directly outputs the final solution to the problem upon execution. This Python code should adhere to the following criteria:

1. The output should only display the final answer of the problem.
2. Utilize a 'final-state-approach' where the code immediately prints the solution after solving the ODE, without showing any intermediate steps.
3. Ensure the answer is rounded to the specified number of significant figures or decimal places. Use Python's `round` function for decimal rounding. For significant figures, include and use the following function in your code:

```python
def round_to_significant_figures(num, sig_figs):
    if num != 0:
        return round(num, -int(math.floor(math.log10(abs(num))) + (1 - sig_figs)))
    else:
        return 0  # Handles the case of num being 0
```

4. Your response should be entirely in Python code, formatted to run directly without modifications.
5. Handle LaTeX expressions in the problem statement carefully to ensure accurate modeling and solution.

Please process the problem according to these instructions, focusing solely on delivering the Python code that meets these requirements.
And Please directly generate the code without any explaintion(except the comments in the code).

Here comes the question:
{question}

Your response:
"""
