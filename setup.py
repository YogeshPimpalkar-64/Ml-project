# responsible for creating ml application as package

from setuptools import find_packages,setup
from typing import List

def get_req(file_path:str)->List[str]:
    """
    this will return  list of requirement
    """
    req_=[]
    with open(file_path) as file_obj:
        requirements=file_obj.readlines()
        requirements=[req.replace('\n','')for req in requirements]

        if '-e .' in requirements:
            requirements.remove('-e .')
    return requirements


setup(
    name='mlproject',
    version='0.0.1',
    author='yogesh',
    author_email='yogeshpimpalkar96@gmail.com',
    packages=find_packages(),
    install_requires=get_req('requirement.txt')



)
