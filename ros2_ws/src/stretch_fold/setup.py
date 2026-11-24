from glob import glob

from setuptools import setup

package_name = "stretch_fold"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Sean May",
    maintainer_email="may.se@northeastern.edu",
    description="T-shirt folding on Hello Robot Stretch",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "fold_node = stretch_fold.fold_node:main",
            "sim_driver = stretch_fold.sim_driver:main",
            "sim_eval = stretch_fold.sim_eval:main",
            "replay = stretch_fold.replay:main",
            "label_run = stretch_fold.runlog:label_main",
            "viewer = stretch_fold.viewer:main",
            "push_runs = stretch_fold.push_runs:main",
        ],
    },
)
