from setuptools import setup

package_name = 'factory_mes_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Andrei Berteanu',
    maintainer_email='student@academic.edu',
    description='MES simulation for Leaf and Casing warehouse inventory and primary line buffers',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mes_sim_node = factory_mes_sim.mes_sim_node:main',
        ],
    },
)
