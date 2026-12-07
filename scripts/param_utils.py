"""Formatting helpers for the legacy log aggregation script."""
import re


def param_to_str_fn(parameters):
    return '_'.join(re.sub(r'[^\w.-]+', '-', f'{key}-{value}')
                    for key, value in parameters.items()) or 'all'


def param_to_str_t(parameters):
    return ', '.join(f'{key}={value}' for key, value in parameters.items()) or 'All runs'


def t_fn(parameters):
    return param_to_str_t(parameters), param_to_str_fn(parameters)
