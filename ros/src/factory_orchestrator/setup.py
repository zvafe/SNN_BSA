from setuptools import setup
import os
from glob import glob

package_name = 'factory_orchestrator'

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
    description='Tier 3 event-driven factory task orchestrator and Greedy baseline dispatcher',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'greedy_dispatcher = factory_orchestrator.greedy_dispatcher:main',
            'edf_hungarian_dispatcher = factory_orchestrator.edf_hungarian_dispatcher:main',
            'cpsat_dispatcher = factory_orchestrator.cpsat_dispatcher:main',
            'terminal_bridge = factory_orchestrator.terminal_bridge:main',
        ],
    },
)
