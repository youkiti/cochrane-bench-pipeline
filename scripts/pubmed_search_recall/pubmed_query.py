"""Parse PubMed Boolean queries without altering phrase or field text."""
from __future__ import annotations

import re

# Measured 2026-09-29: asthma[tiab] and copd[tiab] searches "and copd";
# lowercase or/not are operators, but lowercase and is literal text.
OPERATOR_BUDGET = 1900

PUBMED_OPERATORS = {'AND', 'OR', 'NOT', 'or', 'not'}


def _tokens(query):
    position = 0
    while position < len(query):
        if query[position].isspace():
            position += 1
            continue
        start = position
        if query[position] in '()':
            position += 1
        else:
            while position < len(query) and not query[position].isspace() and query[position] not in '()':
                char = query[position]
                if char in '\"[':
                    end = query.find('\"' if char == '\"' else ']', position + 1)
                    if end < 0:
                        raise ValueError('Unterminated phrase or field tag')
                    position = end + 1
                else:
                    position += 1
        yield query[start:position], start, position


def parse(query):
    tokens = list(_tokens(query))
    position = 0

    def atom():
        nonlocal position
        if position >= len(tokens):
            raise ValueError('Missing operand')
        token = tokens[position][0]
        if token == '(':
            position += 1
            node = expression()
            if position >= len(tokens) or tokens[position][0] != ')':
                raise ValueError('Missing closing parenthesis')
            position += 1
            return node
        start = position
        while position < len(tokens) and tokens[position][0] not in PUBMED_OPERATORS | {'(', ')'}:
            position += 1
        if start == position:
            raise ValueError('Missing operand')
        text = query[tokens[start][1]:tokens[position - 1][2]]
        reference = re.fullmatch(r'#S(\d+)', text)
        return ('ref', int(reference[1])) if reference else ('leaf', text)

    def expression():
        nonlocal position
        node = atom()
        previous_operator = None
        while position < len(tokens) and tokens[position][0] != ')':
            operator = tokens[position][0]
            if operator not in PUBMED_OPERATORS:
                raise ValueError('Missing operator')
            position += 1
            operator = operator.upper()
            right = atom()
            if node[0] == operator and (operator != 'NOT' or previous_operator == operator):
                children = node[1]
            else:
                children = [node]
                node = (operator, children)
            if operator in ('AND', 'OR') and right[0] == operator:
                children.extend(right[1])
            else:
                children.append(right)
            previous_operator = operator
        return node

    tree = expression()
    if position != len(tokens):
        raise ValueError('Unexpected closing parenthesis')
    return tree


def render(node, reference=None):
    """Render iteratively, including trees nested by changing operators."""
    parts, pending = [], [node]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            parts.append(item)
        elif item[0] == 'leaf':
            parts.append(item[1])
        elif item[0] == 'ref':
            parts.append(reference(item[1]) if reference else f'#S{item[1]}')
        else:
            parts.append('(')
            pending.append(')')
            for index in range(len(item[1]) - 1, -1, -1):
                pending.append(item[1][index])
                if index:
                    pending.append(f' {item[0]} ')
    return ''.join(parts)


def terminals(node):
    pending = [node]
    while pending:
        current = pending.pop()
        if current[0] in ('leaf', 'ref'):
            yield current
        else:
            pending.extend(reversed(current[1]))


def wildcards(node):
    return sum(value.count('*') for kind, value in terminals(node) if kind == 'leaf')


def refs(node):
    return {value for kind, value in terminals(node) if kind == 'ref'}


def operators(node):
    total, pending = 0, [node]
    while pending:
        current = pending.pop()
        if current[0] not in ('leaf', 'ref'):
            total += len(current[1]) - 1
            pending.extend(current[1])
    return total


def filter_operators(text):
    return len(re.findall(r'\b(?:AND|OR|NOT)\b', re.sub(r'"[^"]*"', '', text)))
