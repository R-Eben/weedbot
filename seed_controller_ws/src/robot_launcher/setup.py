import os
from glob import glob
from setuptools import setup

package_name = 'robot_launcher'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'desktop'), glob('desktop/*')),
        (os.path.join('share', package_name, 'polkit'), glob('polkit/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Eben Radocchia',
    maintainer_email='eben.radocchia@gmail.com',
    description='GUI for starting, stopping and controlling the robot\'s ROS 2 programs',
    license='TODO',
    entry_points={
        'console_scripts': [
            'launcher = robot_launcher.launcher:main',
        ],
    },
)
