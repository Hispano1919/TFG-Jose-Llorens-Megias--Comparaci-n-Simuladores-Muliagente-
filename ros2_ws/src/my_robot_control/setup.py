from setuptools import find_packages, setup

package_name = 'my_robot_control' 

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jose',
    maintainer_email='pepellorens.19@gmail.com',
    description='',
    license='',
    entry_points={
        'console_scripts': [
            'brain = my_robot_control.brain_node:main'
        ],
    },
)
