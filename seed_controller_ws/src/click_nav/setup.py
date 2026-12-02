import os
from glob import glob
from setuptools import setup

package_name = 'click_nav'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.py'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Eben Radocchia',
    maintainer_email='eben.radocchia@gmail.com',
    description='Click-to-drive GUI and differential drive go-to-goal controller',
    license='TODO',
    entry_points={
        'console_scripts': [
            'click_nav_gui = click_nav.click_nav_gui:main',
            'diff_drive_controller = click_nav.diff_drive_controller:main',
            'diff_drive_motors = click_nav.diff_drive_motors:main',
            'diff_drive_sim = click_nav.diff_drive_sim:main',
            'mocap_pose_node = click_nav.mocap_pose_node:main',
        ],
    },
)
