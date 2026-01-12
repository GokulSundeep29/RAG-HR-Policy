import os
import json
import logging
import functools
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional
import inspect


class LoggerSetup:
    """Singleton logger setup"""
    _instance = None
    _logger = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LoggerSetup, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Initialize logger configuration"""
        # Create logs directory
        logs_dir = Path(__file__).parent.parent / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Create logger
        self._logger = logging.getLogger("rag_api")
        self._logger.setLevel(logging.DEBUG)
        
        # Prevent duplicate handlers
        if self._logger.handlers:
            return
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # File handler for all logs
        log_file = logs_dir / f"rag_api_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        
        # Error file handler
        error_log_file = logs_dir / f"errors_{datetime.now().strftime('%Y%m%d')}.log"
        error_handler = logging.FileHandler(error_log_file, encoding='utf-8')
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(detailed_formatter)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        
        # Add handlers
        self._logger.addHandler(file_handler)
        self._logger.addHandler(error_handler)
        self._logger.addHandler(console_handler)
    
    @property
    def logger(self):
        return self._logger


def get_logger():
    """Get the configured logger instance"""
    return LoggerSetup().logger


def log_function_call(func: Callable) -> Callable:
    """
    Decorator to log function calls, arguments, return values, and exceptions.
    Logs everything to the logs folder.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger()
        func_name = f"{func.__module__}.{func.__name__}"
        
        # Log function entry
        try:
            # Get function signature for better logging
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()
            
            # Format arguments (truncate long strings)
            def format_arg(value):
                if isinstance(value, str):
                    if len(value) > 500:
                        return f"{value[:500]}... (truncated, length: {len(value)})"
                    return value
                elif isinstance(value, (dict, list)):
                    str_repr = json.dumps(value, default=str, ensure_ascii=False)
                    if len(str_repr) > 500:
                        return f"{str_repr[:500]}... (truncated)"
                    return str_repr
                elif hasattr(value, '__dict__'):
                    return str(value)[:200]
                else:
                    return str(value)
            
            args_str = ", ".join([f"{k}={format_arg(v)}" for k, v in bound_args.arguments.items()])
            
            logger.info(f"CALLING {func_name}({args_str})")
            logger.debug(f"Function {func_name} called from {inspect.stack()[1].filename}:{inspect.stack()[1].lineno}")
            
        except Exception as e:
            logger.warning(f"Error formatting function arguments for {func_name}: {str(e)}")
            logger.info(f"CALLING {func_name}(*args, **kwargs)")
        
        # Execute function and log result
        start_time = datetime.now()
        try:
            result = func(*args, **kwargs)
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Format return value
            if result is None:
                result_str = "None"
            elif isinstance(result, (str, int, float, bool)):
                result_str = str(result)
            elif isinstance(result, dict):
                result_str = json.dumps(result, default=str, ensure_ascii=False)
                if len(result_str) > 1000:
                    result_str = f"{result_str[:1000]}... (truncated)"
            elif isinstance(result, list):
                result_str = f"List[{len(result)} items]"
                if len(result) <= 5:
                    result_str = json.dumps(result, default=str, ensure_ascii=False)
            else:
                result_str = str(result)[:200]
            
            logger.info(f"RETURNED {func_name} | Time: {execution_time:.4f}s | Result: {result_str}")
            
            return result
        
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            error_msg = str(e)
            error_traceback = traceback.format_exc()
            
            logger.error(
                f"EXCEPTION in {func_name} | Time: {execution_time:.4f}s | Error: {error_msg}"
            )
            logger.debug(f"Traceback for {func_name}:\n{error_traceback}")
            
            # Re-raise the exception
            raise
    
    return wrapper


def log_async_function_call(func: Callable) -> Callable:
    """
    Decorator to log async function calls, arguments, return values, and exceptions.
    """
    @functools.wraps(func)
    async def async_wrapper(*args, **kwargs):
        logger = get_logger()
        func_name = f"{func.__module__}.{func.__name__}"
        
        # Log function entry
        try:
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()
            
            def format_arg(value):
                if isinstance(value, str):
                    if len(value) > 500:
                        return f"{value[:500]}... (truncated, length: {len(value)})"
                    return value
                elif isinstance(value, (dict, list)):
                    str_repr = json.dumps(value, default=str, ensure_ascii=False)
                    if len(str_repr) > 500:
                        return f"{str_repr[:500]}... (truncated)"
                    return str_repr
                elif hasattr(value, '__dict__'):
                    return str(value)[:200]
                else:
                    return str(value)
            
            args_str = ", ".join([f"{k}={format_arg(v)}" for k, v in bound_args.arguments.items()])
            logger.info(f"→ CALLING ASYNC {func_name}({args_str})")
            logger.debug(f"Async function {func_name} called from {inspect.stack()[1].filename}:{inspect.stack()[1].lineno}")
            
        except Exception as e:
            logger.warning(f"Error formatting function arguments for {func_name}: {str(e)}")
            logger.info(f"→ CALLING ASYNC {func_name}(*args, **kwargs)")
        
        # Execute function and log result
        start_time = datetime.now()
        try:
            result = await func(*args, **kwargs)
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Format return value
            if result is None:
                result_str = "None"
            elif isinstance(result, (str, int, float, bool)):
                result_str = str(result)
            elif isinstance(result, dict):
                result_str = json.dumps(result, default=str, ensure_ascii=False)
                if len(result_str) > 1000:
                    result_str = f"{result_str[:1000]}... (truncated)"
            elif isinstance(result, list):
                result_str = f"List[{len(result)} items]"
                if len(result) <= 5:
                    result_str = json.dumps(result, default=str, ensure_ascii=False)
            else:
                result_str = str(result)[:200]
            
            logger.info(f"RETURNED ASYNC {func_name} | Time: {execution_time:.4f}s | Result: {result_str}")
            
            return result
        
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            error_msg = str(e)
            error_traceback = traceback.format_exc()
            
            logger.error(
                f"EXCEPTION in ASYNC {func_name} | Time: {execution_time:.4f}s | Error: {error_msg}"
            )
            logger.debug(f"Traceback for {func_name}:\n{error_traceback}")
            
            # Re-raise the exception
            raise
    
    return async_wrapper


# Convenience decorator that handles both sync and async
def log_all(func: Callable) -> Callable:
    """
    Universal decorator that works for both sync and async functions.
    Automatically detects and uses the appropriate logging decorator.
    """
    if inspect.iscoroutinefunction(func):
        return log_async_function_call(func)
    else:
        return log_function_call(func)

