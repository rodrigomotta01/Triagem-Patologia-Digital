from setuptools import setup, find_packages

setup(
    name="pathoshift",
    version="2.0.0",
    description="PathoShift-CRC (2026/2): Triagem Robusta em Patologia Digital (CPU-only)",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=2.0.0,<3.0.0",
        "Pillow>=10.0.0",
        "scipy>=1.14.0",
        "scikit-image>=0.24.0",
        "scikit-learn==1.9.1",
        "pandas>=2.2.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "PyYAML>=6.0",
        "tqdm>=4.66.0",
        "joblib>=1.4.0",
    ],
    entry_points={
        "console_scripts": [
            "pathoshift=pathoshift.cli:main",
        ],
    },
)
