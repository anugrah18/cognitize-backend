import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger()

for handler in logger.handlers:
    handler.setFormatter(logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s',
                                           datefmt='%Y-%m-%d %H:%M:%S'))
