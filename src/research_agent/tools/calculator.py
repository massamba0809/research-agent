import ast
import math
import operator
from pydantic import Field

from research_agent.core.exceptions import ToolExecutionError
from research_agent.tools.base import Tool, ToolArguments

# limites pour éviter les calculs énormes
MAX_EXPRESSION_LENGTH = 200
MAX_INTEGER_BITS = 4_000

# opérations autorisées dans la calculatrice
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"abs": abs, "round": round, "sqrt": math.sqrt, "min": min, "max": max}


# on calcule une expression sans utiliser eval
def evaluer_expression(expression: str) -> int | float:
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ToolExecutionError(f"Expression trop longue (max {MAX_EXPRESSION_LENGTH} caractères).")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError:
        raise ToolExecutionError(f"Expression invalide : '{expression}'.") from None
    return _evaluer_noeud(tree.body)


# on évalue l'arbre de l'expression morceau par morceau
def _evaluer_noeud(node: ast.AST) -> int | float:
    # un simple nombre
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value

    # un signe moins ou plus devant
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _verifier_taille(_UNARY_OPERATORS[type(node.op)](_evaluer_noeud(node.operand)))

    # une opération entre deux valeurs
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluer_noeud(node.left)
        right = _evaluer_noeud(node.right)
        if isinstance(node.op, ast.Pow):
            _verifier_puissance(left, right)
        try:
            return _verifier_taille(_BINARY_OPERATORS[type(node.op)](left, right))
        except ZeroDivisionError:
            raise ToolExecutionError("Division par zéro.") from None
        except OverflowError:
            raise ToolExecutionError("Résultat trop grand.") from None

    # un appel de fonction comme sqrt(4)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        arguments = [_evaluer_noeud(argument) for argument in node.args]
        try:
            return _verifier_taille(_FUNCTIONS[node.func.id](*arguments))
        except (TypeError, ValueError) as error:
            raise ToolExecutionError(f"Appel invalide de {node.func.id}() : {error}") from None

    # tout le reste est refusé
    raise ToolExecutionError(
        f"Élément non autorisé dans l'expression : {type(node).__name__}. "
        f"Autorisés : nombres, + - * / // % **, parenthèses, {', '.join(_FUNCTIONS)}."
    )


# on bloque les puissances qui donnent un nombre géant
def _verifier_puissance(base: int | float, exponent: int | float) -> None:
    if isinstance(base, int) and isinstance(exponent, int) and abs(base) > 1:
        if base.bit_length() * abs(exponent) > MAX_INTEGER_BITS:
            raise ToolExecutionError("Résultat trop grand.")


# on vérifie que le résultat reste raisonnable
def _verifier_taille(value: int | float) -> int | float:
    if isinstance(value, int) and value.bit_length() > MAX_INTEGER_BITS:
        raise ToolExecutionError("Résultat trop grand.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolExecutionError("Résultat non fini (infini ou NaN).")
    return value


# arguments de l'outil calculatrice
class CalculatorArguments(ToolArguments):
    expression: str = Field(
        min_length=1,
        max_length=MAX_EXPRESSION_LENGTH,
        description="Expression arithmétique, ex. '(4.2 - 3.5) / 3.5 * 100'. "
        "Opérateurs : + - * / // % ** et parenthèses. Fonctions : abs, round, sqrt, min, max.",
    )


# fonction appelée quand le modèle utilise la calculatrice
async def lancer_calculatrice(arguments: CalculatorArguments) -> dict:
    result = evaluer_expression(arguments.expression)
    return {"expression": arguments.expression, "result": result}


# l'outil calculatrice prêt à être enregistré
outil_calculatrice = Tool(
    name="calculator",
    description="Effectue un calcul arithmétique exact (pourcentages, ratios, écarts, moyennes). "
    "À utiliser plutôt que de calculer de tête.",
    arguments_model=CalculatorArguments,
    handler=lancer_calculatrice,
    timeout_seconds=5,
)
