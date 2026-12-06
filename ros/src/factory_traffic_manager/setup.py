from setuptools import setup
import os
from glob import glob

package_name = 'factory_traffic_manager'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Andrei Berteanu',
    maintainer_email='student@academic.edu',
    description='Centralized topological roadmap traffic manager with bay lease locks and pure pursuit',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'traffic_manager_node = factory_traffic_manager.traffic_manager_node:main',
        ],
    },
)
