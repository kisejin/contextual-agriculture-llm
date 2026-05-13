#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Example test file.
"""

import pytest


def test_example():
    """Example test case."""
    assert True


def test_addition():
    """Test basic addition."""
    assert 1 + 1 == 2


class TestExample:
    """Example test class."""
    
    def test_method(self):
        """Test method example."""
        assert "hello".upper() == "HELLO"
