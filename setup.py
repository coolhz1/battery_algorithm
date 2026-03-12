from setuptools import setup, find_packages

setup(
    name="battery_algorithm",
    version="0.1.0",
    description="大容量磷酸铁锂储能电池RUL预测系统",
    author="",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scipy>=1.7.0",
        "scikit-learn>=0.24.0",
        "matplotlib>=3.4.0",
        "PyYAML>=5.4.0",
        "torch>=1.9.0",
        "tqdm>=4.62.0",
    ],
    extras_require={
        "dev": ["pytest>=6.2.0", "jupyter>=1.0.0"],
    },
)
