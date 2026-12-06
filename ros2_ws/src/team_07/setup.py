from glob import glob

from setuptools import setup

package_name = "team_07"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        (
            "share/" + package_name + "/models",
            [*glob("models/*.onnx"), "models/README.egm.md"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="student",
    maintainer_email="student@example.com",
    description="ERICA 캠퍼스 주행 과제 뼈대: /cmd_ackermann을 직접 보내는 주행 노드와 경로 추종 도우미",
    license="MIT",
    entry_points={
        "console_scripts": [
            "driver = team_07.driver:main",
            "teleop_keys = team_07.teleop_keys:main",
            "record_frames = team_07.record_frames:main",
            "record_demo = team_07.record_demo:main",
            "record_yolo = team_07.record_yolo:main",
        ],
    },
)
