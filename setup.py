from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="vision-industrial-drawing",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Vision-Language Reasoning for Industrial Drawings using CLIP and Donut",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/vision-industrial-drawing",
    packages=find_packages(where="src"),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.9.0",
        "torchvision>=0.10.0",
        "transformers>=4.20.0",
        "datasets>=2.0.0",
        "Pillow>=9.0.0",
        "opencv-python>=4.5.0",
        "numpy>=1.21.0",
        "PyYAML>=6.0",
        "tqdm>=4.60.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=3.0",
            "black>=22.0",
            "flake8>=4.0",
            "isort>=5.10",
            "mypy>=0.950",
        ],
        "notebooks": [
            "jupyter>=1.0",
            "jupyterlab>=3.0",
            "matplotlib>=3.5",
            "seaborn>=0.11",
        ],
    },
)
