from setuptools import find_packages, setup

package_name = 'my_robot_rl'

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
    description='MARL environment for ROS2 + Gazebo',
    license='',
    entry_points={
        'console_scripts': [
            'train = my_robot_rl.train:train',
            'eval  = my_robot_rl.train:eval_and_render',
        ],
    },
)
