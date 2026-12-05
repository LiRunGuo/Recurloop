"""Apply previously identified benchmark-test and answer-extraction corrections."""
import ast
from decimal import Decimal, InvalidOperation
import re


def numeric_answer(text):
    text = text.replace('−', '-').replace(',', '')
    monetary = list(re.finditer(r'([-+]?\d+)\s+dollars?\s+and\s+(\d+)\s+cents?', text, re.I))
    numbers = list(re.finditer(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)', text))
    if not numbers:
        return text.strip()
    if monetary and monetary[-1].end() >= numbers[-1].end():
        dollars = Decimal(monetary[-1].group(1))
        cents = Decimal(monetary[-1].group(2)) / 100
        value = dollars - cents if monetary[-1].group(1).startswith('-') else dollars + cents
    else:
        value = Decimal(numbers[-1].group())
    return format(value.normalize(), 'f')


def gsm_result(completion, reference):
    answer = numeric_answer(completion)
    label = numeric_answer(reference['short_answer'])
    return dict(exact_match=int(answer == label), model_answer=answer)


def corrected_test(task, identifier, test):
    if task == 'humanevalplus' and identifier == 'HumanEval/32':
        old = 'assert _poly(*candidate(*inp), inp) <= 0.0001'
        new = 'assert abs(_poly(inp[0], candidate(*inp))) <= 0.0001'
        assert test.count(old) == 1
        test = test.replace(old, new)
    if task == 'mbppplus':
        tree = ast.parse(test)
        repaired = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == 'assertion':
                if not any(isinstance(child, ast.Assert) for child in ast.walk(node)):
                    assert any(isinstance(child, ast.Name) and child.id == 'exact_match' for child in ast.walk(node))
                    node.body.append(ast.Assert(test=ast.Name(id='exact_match', ctx=ast.Load()), msg=None))
                    repaired.append(node.name)
        if repaired:
            assert identifier in ('737', '787', '794')
            test = ast.unparse(ast.fix_missing_locations(tree))
    return test


def plane179(completion, last_boxed, remove_boxed):
    """Compare the full final plane equation, including all four coefficients."""
    if not completion.strip():
        return False, ''
    import sympy
    from sympy.parsing.sympy_parser import implicit_multiplication_application, parse_expr, standard_transformations
    boxed = last_boxed(completion)
    candidate = remove_boxed(boxed) if boxed else completion.strip().splitlines()[-1]
    if not boxed:
        inline = [value for value in re.findall(r'\$([^$]+)\$', candidate) if '=' in value]
        if inline:
            candidate = inline[-1]
        else:
            candidate = re.sub(r'^.*(?:final answer is|equation of the plane is)\s*', '', candidate, flags=re.I)
            candidate = re.sub(r'\.\s*I hope.*$', '', candidate, flags=re.I)
    candidate = candidate.replace('\\left', '').replace('\\right', '').replace('$', '').strip(' .')
    if candidate.count('=') != 1 or not re.fullmatch(r'[xyz0-9+*/^().=\s-]+', candidate):
        return None, candidate
    left, right = candidate.split('=')
    symbols = sympy.symbols('x y z')
    local = dict(zip('xyz', symbols))
    transforms = standard_transformations + (implicit_multiplication_application,)
    try:
        expression = (
            parse_expr(left.replace('^', '**'), local_dict=local, transformations=transforms)
            - parse_expr(right.replace('^', '**'), local_dict=local, transformations=transforms)
        )
        polynomial = sympy.Poly(expression, *symbols)
    except Exception:
        return None, candidate
    if polynomial.total_degree() != 1:
        return False, candidate
    coefficients = [polynomial.coeff_monomial(symbol) for symbol in symbols] + [polynomial.coeff_monomial(1)]
    expected = [5, -7, 11, 4]
    scale = coefficients[0] / expected[0]
    return bool(scale != 0 and all(sympy.simplify(actual - scale * target) == 0 for actual, target in zip(coefficients, expected))), candidate
